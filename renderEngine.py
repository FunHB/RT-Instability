import struct
import time
import zlib
from pathlib import Path
from typing import Tuple

import numpy as np

import compushady.formats
import glfw
from compushady import Buffer, Compute, Texture2D, HEAP_READBACK, HEAP_UPLOAD
from compushady.shaders import hlsl
from compushady.utils import create_swapchain_from_glfw

from Types import Particles
from computeEngine import ComputeEngine, Align256

SHADER_DIRECTORY = 'Shaders/Render/'

CLEAR_RENDER_TARGET_SHADER_PATH = SHADER_DIRECTORY + 'ClearRenderTarget.hlsl'
DRAW_PARTICLES_SHADER_PATH = SHADER_DIRECTORY + 'DrawParticles.hlsl'


def _WritePng(path: Path, rgbPixels: np.ndarray) -> None:
    height, width, _ = rgbPixels.shape
    imageData = b''.join(b'\x00' + row.tobytes() for row in rgbPixels)

    def chunk(chunkType: bytes, data: bytes) -> bytes:
        return (
            struct.pack('!I', len(data))
            + chunkType
            + data
            + struct.pack('!I', zlib.crc32(chunkType + data) & 0xFFFFFFFF)
        )

    with path.open('wb') as imageFile:
        imageFile.write(b'\x89PNG\r\n\x1a\n')
        imageFile.write(chunk(b'IHDR', struct.pack('!2I5B', width, height, 8, 2, 0, 0, 0)))
        imageFile.write(chunk(b'IDAT', zlib.compress(imageData)))
        imageFile.write(chunk(b'IEND', b''))


class RenderEngine:
    def __init__(self, particles: Particles, bounds: Tuple[float, float, float, float], computeEngine: ComputeEngine, print: bool = False, runDirectory: Path = Path('.'), snapshotIntervalFrames: int = 1000):
        self.computeEngine = computeEngine
        self.particles = particles
        self.bounds = bounds
        self.print = print
        self.snapshotIntervalFrames = snapshotIntervalFrames

        self.snapshotDirectory = runDirectory / 'Snapshots'

        self.particleSize = 2   # px
        self.colors = np.array([0xFF000000, 0xFFFF7700, 0xFF222282], dtype=np.uint32)

        boundsWidth = (self.bounds[1] - self.bounds[0])
        boundsHeight = (self.bounds[3] - self.bounds[2])

        baseHeight = 900
        baseWidth = 1600

        self.aspectRatio = abs(boundsWidth / boundsHeight)
        height = baseHeight if boundsHeight >= boundsWidth else int(baseWidth // self.aspectRatio)
        width = baseWidth if boundsWidth > boundsHeight else int(baseHeight * self.aspectRatio)

        self.fps = 30
        self.lastRender = time.perf_counter()
        # self.nextSnapshotFrame = self.snapshotIntervalFrames
        self.nextSnapshotFrame = 0

        if not glfw.init():
            raise RuntimeError('Failed to initialize GLFW.')

        glfw.window_hint(glfw.CLIENT_API, glfw.NO_API)
        self.window = glfw.create_window(width, height, 'Simulation', None, None)

        if not self.window:
            glfw.terminate()
            raise RuntimeError('Failed to create GLFW window.')

        self.width, self.height = glfw.get_framebuffer_size(self.window)

        self.swapchain = create_swapchain_from_glfw(self.window, format=compushady.formats.B8G8R8A8_UNORM)
        self.renderTarget = Texture2D(self.width, self.height, compushady.formats.B8G8R8A8_UNORM)
        self.snapshotReadbackBuffer = Buffer(self.width * self.height * 4, HEAP_READBACK)

        self.InitializeBuffers()
        self.InitializeShader()

    def InitializeBuffers(self):
        self.clearConfigBuffer = Buffer(Align256(3 * 4))
        self.clearConfigUpload = Buffer(self.clearConfigBuffer.size, HEAP_UPLOAD)

        self.clearConfigUpload.upload(struct.pack('3I', self.width, self.height, self.colors[0]))
        self.clearConfigUpload.copy_to(self.clearConfigBuffer)

        self.renderConfigBuffer = Buffer(Align256((4 + 4) * 4))
        self.renderConfigUpload = Buffer(self.renderConfigBuffer.size, HEAP_UPLOAD)

        self.renderConfigUpload.upload(struct.pack('4I4f', self.particles.size, self.width, self.height, self.particleSize, *self.bounds))
        self.renderConfigUpload.copy_to(self.renderConfigBuffer)

        self.colorsBuffer = Buffer(4 * self.colors.size, format=compushady.formats.B8G8R8A8_UNORM)
        self.colorsUpload = Buffer(self.colorsBuffer.size, HEAP_UPLOAD)

        self.colorsUpload.upload(self.colors.tobytes())
        self.colorsUpload.copy_to(self.colorsBuffer)

    def InitializeShader(self):

        with open(CLEAR_RENDER_TARGET_SHADER_PATH) as file:
            clearShader = hlsl.compile(file.read())

        self.clearRenderTarget = Compute(
            shader=clearShader,
            cbv=[self.clearConfigBuffer],
            uav=[self.renderTarget]
        )

        with open(DRAW_PARTICLES_SHADER_PATH) as file:
            drawParticlesShader = hlsl.compile(file.read())

        self.drawParticles = [
            Compute(shader=drawParticlesShader, cbv=[self.renderConfigBuffer], srv=[self.computeEngine.RenderParticlesBuffers[0], self.colorsBuffer], uav=[self.renderTarget]),
            Compute(shader=drawParticlesShader, cbv=[self.renderConfigBuffer], srv=[self.computeEngine.RenderParticlesBuffers[1], self.colorsBuffer], uav=[self.renderTarget])
        ]

        self.clearDispatchX = (self.width + 15) // 16
        self.clearDispatchY = (self.height + 15) // 16
        self.drawDispatchX = (self.particles.size + 127) // 128

    def Update(self):
        # Select the latest compact, double-buffered simulation snapshot.
        renderBufferIndex = self.computeEngine.GetRenderBufferIndex()
        self.clearRenderTarget.dispatch(self.clearDispatchX, self.clearDispatchY, 1)
        self.drawParticles[renderBufferIndex].dispatch(self.drawDispatchX, 1, 1)
        self.swapchain.present(self.renderTarget)

        simulationFrame = self.computeEngine.frame
        if self.print and simulationFrame >= self.nextSnapshotFrame:
            self.SaveSnapshot(simulationFrame)
            self.nextSnapshotFrame = (simulationFrame // self.snapshotIntervalFrames + 1) * self.snapshotIntervalFrames

        glfw.set_window_title(self.window, f"Simulation | {simulationFrame * self.computeEngine.dt:.2f} s")

    def SaveSnapshot(self, frame: int) -> None:
        self.renderTarget.copy_to(self.snapshotReadbackBuffer, width=self.width, height=self.height)
        bgraPixels = np.frombuffer(self.snapshotReadbackBuffer.readback2d(self.width * 4, self.width, self.height, 4), dtype=np.uint8).reshape(self.height, self.width, 4)

        rgbPixels = bgraPixels[:, :, [2, 1, 0]]

        self.snapshotDirectory.mkdir(parents=True, exist_ok=True)
        snapshotPath = self.snapshotDirectory / f'frame_{frame:08d}.png'
        _WritePng(snapshotPath, rgbPixels)

    def RenderLoop(self):
        try:
            while not glfw.window_should_close(self.window):
                now = time.perf_counter()
                
                if now - self.lastRender >= 1 / self.fps:
                    self.lastRender = now
                    self.Update()

                glfw.poll_events()
        finally:
            glfw.destroy_window(self.window)
            glfw.terminate()
