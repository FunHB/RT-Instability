import struct
import threading
from typing import Tuple
from queue import SimpleQueue, Empty

import numpy as np

from Types import Particles

import compushady
import compushady.formats
from compushady import Buffer, HEAP_READBACK, HEAP_UPLOAD, Compute
from compushady.shaders import hlsl

THREAD_NUM = 128

SHADER_DIRECTORY = 'Shaders/Compute/'

COMPUTE_FORCES_SHADER_PATH = SHADER_DIRECTORY + 'ComputeForces.hlsl'
COMPUTE_CENTER_OF_MASS_SHADER_PATH = SHADER_DIRECTORY + 'ComputeCenterOfMass.hlsl'
FINALIZE_REFERENCE_PLANE_SHADER_PATH = SHADER_DIRECTORY + 'FinalizeReferencePlane.hlsl'
COMPUTE_POSITIONS_SHADER_PATH = SHADER_DIRECTORY + 'ComputePositions.hlsl'
COUNT_PARTICLES_SHADER_PATH = SHADER_DIRECTORY + 'CountParticlesPerCell.hlsl'
PREFIX_SUM_BLOCKS_SHADER_PATH = SHADER_DIRECTORY + 'PrefixSum.hlsl'
PREFIX_SUM_BLOCK_SUMS_SHADER_PATH = SHADER_DIRECTORY + 'PrefixSumBlockSums.hlsl'
PREFIX_SUM_FINALIZE_SHADER_PATH = SHADER_DIRECTORY + 'PrefixSumFinalize.hlsl'
SORT_PARTICLE_INDICES_SHADER_PATH = SHADER_DIRECTORY + 'SortParticleIndices.hlsl'
PACK_RENDER_PARTICLES_SHADER_PATH = SHADER_DIRECTORY + 'PackRenderParticles.hlsl'
CLEAR_SHADER_PATH = SHADER_DIRECTORY + 'ClearShader.hlsl'
PRESHADER_PATH = SHADER_DIRECTORY + 'PreShader.hlsl'

def Align256(size):
    return (size + 255) & ~255

class ComputeEngine:
    def __init__(self, particles: Particles, dt: float, gravity: Tuple[float, float], interfaceY: float = 0.0):
        self.particles = particles
        self.interfaceY = interfaceY
        initialParticles = self.particles.particles
        self.initialCenterOfMassY = float(np.average(
            initialParticles['position'][:, 1],
            weights=initialParticles['mass'],
        ))

        maxSigma = np.max(self.particles.particles['sigma'])
        rCut = 2.5 * maxSigma
        self.gravity = np.array(gravity, dtype=np.float32)

        padding = 1.1
        self.gridSize = np.ceil(
            np.array([
                (self.particles.bounds[1] - self.particles.bounds[0]), 
                (self.particles.bounds[3] - self.particles.bounds[2])
            ]) / (rCut * padding)
        ).astype(np.uint32)

        self.numberOfCells = int(self.gridSize[0] * self.gridSize[1])

        self.dt = dt
        self.frame = 0

        self._energyReadbackConfigured = False
        self._energyReadbackEnabled = False
        self._energyStopEvent = threading.Event()
        self._energyStateLock = threading.Lock()
        self._energySamples = SimpleQueue()
        self._energyReadbackThread = None

        self.particleDispatchX = (self.particles.size + THREAD_NUM - 1) // THREAD_NUM
        self.cellDispatchX = (self.numberOfCells + THREAD_NUM - 1) // THREAD_NUM

        if self.cellDispatchX > THREAD_NUM:
            raise ValueError(f'Grid is too large for two-level scan: {self.numberOfCells} cells (max {THREAD_NUM * THREAD_NUM}).')

        self.InitializeConstantBuffers()
        self.InitializeIOBuffers()
        
        self.UpdateParticles()
        
        self.InitializeShader()

        self._renderBufferLock = threading.Lock()
        self._renderBufferIndex = 0
        self.packRenderParticles[0].dispatch(self.particleDispatchX, 1, 1)

        if 'EnergyBuffer' in self.__dict__:
            self.ConfigureAsyncReadback(sourceBuffer=self.EnergyBuffer, sampleSize=48 * self.particleDispatchX, intervalFrames=120, slots=4, lagSamples=2)
        
    def InitializeConstantBuffers(self):
        # Config
        self.configBuffer = Buffer(Align256(6 * 4))
        self.configUpload = Buffer(self.configBuffer.size, HEAP_UPLOAD)

        self.configUpload.upload(struct.pack('I2II2f', self.particles.size, *self.gridSize, 0, *self.gravity))
        self.configUpload.copy_to(self.configBuffer)

        self.referencePlaneConfigBuffer = Buffer(Align256(12))
        self.referencePlaneConfigUpload = Buffer(self.referencePlaneConfigBuffer.size, HEAP_UPLOAD)
        self.referencePlaneConfigUpload.upload(struct.pack(
            'I2f',
            self.particleDispatchX,
            self.interfaceY,
            self.initialCenterOfMassY,
        ))
        self.referencePlaneConfigUpload.copy_to(self.referencePlaneConfigBuffer)

        # Bounds
        self.boundsBuffer = Buffer(Align256(4 * 4))
        self.boundsUpload = Buffer(self.boundsBuffer.size, HEAP_UPLOAD)

        self.boundsUpload.upload(struct.pack('4f', *self.particles.bounds))
        self.boundsUpload.copy_to(self.boundsBuffer)

        # Time
        self.timeBuffer = Buffer(2 * 4, stride=4)
        self.timeUpload = Buffer(self.timeBuffer.size, HEAP_UPLOAD)

        self.timeUpload.upload(struct.pack('If', self.frame, self.dt))
        self.timeUpload.copy_to(self.timeBuffer)

        # Clear shader config
        self.clearConfigBuffer = Buffer(Align256(4))
        self.clearConfigUpload = Buffer(self.clearConfigBuffer.size, HEAP_UPLOAD)

        self.clearConfigUpload.upload(struct.pack('I', self.numberOfCells))
        self.clearConfigUpload.copy_to(self.clearConfigBuffer)

    def InitializeIOBuffers(self):
        self.ParticlesBuffer = Buffer(self.particles.bufferSize * self.particles.size, stride=self.particles.bufferSize)
        self.ParticlesUpload = Buffer(self.ParticlesBuffer.size, HEAP_UPLOAD)

        self.RenderParticlesBuffers = [
            Buffer(12 * self.particles.size, stride=12),
            Buffer(12 * self.particles.size, stride=12),
        ]

        self.EnergyBuffer = Buffer(48 * self.particleDispatchX, stride=48)
        self.TotalEnergyBuffer = Buffer(4, format=compushady.formats.R32_FLOAT)
        self.CenterOfMassBuffer = Buffer(16 * self.particleDispatchX, stride=16)
        self.ReferencePlaneBuffer = Buffer(4, stride=4)

        self.CellCountsBuffer = Buffer(4 * self.numberOfCells, format=compushady.formats.R32_UINT)
        self.CellOffsetsBuffer = Buffer(int(4 * (self.gridSize[0] * self.gridSize[1] + 1)), format=compushady.formats.R32_UINT)
        self.CellWriteHeadsBuffer = Buffer(4 * self.numberOfCells, format=compushady.formats.R32_UINT)
        self.BlockSumsBuffer = Buffer(4 * self.cellDispatchX, format=compushady.formats.R32_UINT)
        self.BlockOffsetsBuffer = Buffer(4 * self.cellDispatchX, format=compushady.formats.R32_UINT)
        self.ParticleCellIndicesBuffer = Buffer(4 * self.particles.size, format=compushady.formats.R32_UINT)

        self.SortedParticleIndicesBuffer = Buffer(4 * self.particles.size, format=compushady.formats.R32_UINT)
    
    def InitializeShader(self):

        with open(PRESHADER_PATH) as file:
            preShader = hlsl.compile(file.read())
        
        self.preShader = Compute(
            shader=preShader,
            uav=[self.timeBuffer]
        )

        with open(CLEAR_SHADER_PATH) as file:
            clearShader = hlsl.compile(file.read())

        self.clearCellCounts = Compute(
            shader=clearShader,
            cbv=[self.clearConfigBuffer],
            uav=[self.CellCountsBuffer]
        )

        with open(COUNT_PARTICLES_SHADER_PATH) as file:
            countParticlesPerCell = hlsl.compile(file.read())

        self.countParticlesPerCell = Compute(
            shader=countParticlesPerCell,
            cbv=[self.configBuffer, self.boundsBuffer],
            srv=[self.ParticlesBuffer],
            uav=[self.CellCountsBuffer, self.ParticleCellIndicesBuffer]
        )

        with open(PREFIX_SUM_BLOCKS_SHADER_PATH) as file:
            prefixSumBlocks = hlsl.compile(file.read())

        self.prefixSumBlocks = Compute(
            shader=prefixSumBlocks,
            cbv=[self.configBuffer],
            uav=[self.CellCountsBuffer, self.CellOffsetsBuffer, self.BlockSumsBuffer]
        )

        with open(PREFIX_SUM_BLOCK_SUMS_SHADER_PATH) as file:
            prefixSumBlockSums = hlsl.compile(file.read())

        self.prefixSumBlockSums = Compute(
            shader=prefixSumBlockSums,
            cbv=[self.configBuffer],
            uav=[self.BlockSumsBuffer, self.BlockOffsetsBuffer]
        )

        with open(PREFIX_SUM_FINALIZE_SHADER_PATH) as file:
            prefixSumFinalize = hlsl.compile(file.read())

        self.prefixSumFinalize = Compute(
            shader=prefixSumFinalize,
            cbv=[self.configBuffer],
            srv=[self.BlockOffsetsBuffer],
            uav=[self.CellOffsetsBuffer, self.CellWriteHeadsBuffer]
        )

        with open(SORT_PARTICLE_INDICES_SHADER_PATH) as file:
            sortParticleIndices = hlsl.compile(file.read())

        self.sortParticleIndices = Compute(
            shader=sortParticleIndices,
            cbv=[self.configBuffer],
            srv=[self.ParticleCellIndicesBuffer],
            uav=[self.CellWriteHeadsBuffer, self.SortedParticleIndicesBuffer]
        )

        with open(COMPUTE_POSITIONS_SHADER_PATH) as file:
            computePositions = hlsl.compile(file.read())

        self.computePositions = Compute(
            shader=computePositions,
            cbv=[self.configBuffer, self.boundsBuffer],
            srv=[self.timeBuffer, self.TotalEnergyBuffer],
            uav=[self.ParticlesBuffer]
        )

        with open(COMPUTE_FORCES_SHADER_PATH) as file:
            computeForces = hlsl.compile(file.read())

        self.computeForces = Compute(
            shader=computeForces,
            cbv=[self.configBuffer, self.boundsBuffer],
            srv=[self.CellOffsetsBuffer, self.SortedParticleIndicesBuffer, self.timeBuffer, self.ReferencePlaneBuffer],
            uav=[self.ParticlesBuffer, self.EnergyBuffer]
        )

        with open(COMPUTE_CENTER_OF_MASS_SHADER_PATH) as file:
            computeCenterOfMass = hlsl.compile(file.read())

        self.computeCenterOfMass = Compute(
            shader=computeCenterOfMass,
            cbv=[self.configBuffer, self.boundsBuffer],
            srv=[self.ParticlesBuffer],
            uav=[self.CenterOfMassBuffer]
        )

        with open(FINALIZE_REFERENCE_PLANE_SHADER_PATH) as file:
            finalizeReferencePlane = hlsl.compile(file.read())

        self.finalizeReferencePlane = Compute(
            shader=finalizeReferencePlane,
            cbv=[self.referencePlaneConfigBuffer],
            srv=[self.CenterOfMassBuffer],
            uav=[self.ReferencePlaneBuffer]
        )

        with open(PACK_RENDER_PARTICLES_SHADER_PATH) as file:
            packRenderParticles = hlsl.compile(file.read())

        self.packRenderParticles = [
            Compute(shader=packRenderParticles, cbv=[self.configBuffer], srv=[self.ParticlesBuffer], uav=[self.RenderParticlesBuffers[0]]),
            Compute(shader=packRenderParticles, cbv=[self.configBuffer], srv=[self.ParticlesBuffer], uav=[self.RenderParticlesBuffers[1]])
        ]

        with open(SHADER_DIRECTORY + 'ReduceEnergy.hlsl') as file:
            reduceEnergyShader = hlsl.compile(file.read())

        self.energyConfigBuffer = Buffer(Align256(4))
        self.energyConfigUpload = Buffer(self.energyConfigBuffer.size, HEAP_UPLOAD)
        self.energyConfigUpload.upload(struct.pack('I', self.particleDispatchX))
        self.energyConfigUpload.copy_to(self.energyConfigBuffer)
        self.reduceEnergy = Compute(shader=reduceEnergyShader, cbv=[self.energyConfigBuffer], srv=[self.EnergyBuffer], uav=[self.TotalEnergyBuffer])

    def UpdateParticles(self) -> None:
        buffer = self.particles.Get().tobytes()
        self.ParticlesUpload.upload(buffer)
        self.ParticlesUpload.copy_to(self.ParticlesBuffer)

    def CalculateCells(self) -> None:
        self.clearCellCounts.dispatch(self.cellDispatchX, 1, 1)
        self.countParticlesPerCell.dispatch(self.particleDispatchX, 1, 1)
        self.prefixSumBlocks.dispatch(self.cellDispatchX, 1, 1)
        self.prefixSumBlockSums.dispatch(1, 1, 1)
        self.prefixSumFinalize.dispatch(self.cellDispatchX, 1, 1)
        self.sortParticleIndices.dispatch(self.particleDispatchX, 1, 1)

    def Dispatch(self) -> None:
        self.frame += 1

        self.preShader.dispatch(1, 1, 1)

        # compute cells and upload cell offsets
        self.CalculateCells()

        self.computeCenterOfMass.dispatch(self.particleDispatchX, 1, 1)
        self.finalizeReferencePlane.dispatch(1, 1, 1)

        # dispatch compute shader
        self.computeForces.dispatch(self.particleDispatchX, 1, 1)
        self._ScheduleAsyncReadback()
        self.computePositions.dispatch(self.particleDispatchX, 1, 1)

        nextIndex = 1 - self._renderBufferIndex
        self.packRenderParticles[nextIndex].dispatch(self.particleDispatchX, 1, 1)
        with self._renderBufferLock:
            self._renderBufferIndex = nextIndex

    def GetRenderParticlesBuffer(self):
        with self._renderBufferLock:
            return self.RenderParticlesBuffers[self._renderBufferIndex]

    def GetRenderBufferIndex(self):
        with self._renderBufferLock:
            return self._renderBufferIndex

    def ConfigureAsyncReadback(self, sourceBuffer: Buffer, sampleSize: int, intervalFrames: int = 120, slots: int = 4, lagSamples: int = 2):
        if sampleSize <= 0:
            raise ValueError('sampleSize must be greater than 0.')
        if intervalFrames <= 0:
            raise ValueError('intervalFrames must be greater than 0.')
        if slots < 2:
            raise ValueError('slots must be at least 2.')
        if lagSamples < 1:
            raise ValueError('lagSamples must be at least 1.')

        self._energySourceBuffer = sourceBuffer
        self._energySampleSize = sampleSize
        self._energyIntervalFrames = intervalFrames
        self._energyLagSamples = lagSamples
        self._energyReadbackBuffers = [Buffer(sampleSize, HEAP_READBACK) for _ in range(slots)]

        with self._energyStateLock:
            self._energySlotFrames = [-1] * slots
            self._energyWriteSlot = 0

        self._energyReadbackConfigured = True
        self._energyReadbackEnabled = True

        if self._energyReadbackThread is None or not self._energyReadbackThread.is_alive():
            self._energyStopEvent.clear()
            self._energyReadbackThread = threading.Thread(target=self._AsyncReadbackLoop, daemon=True)
            self._energyReadbackThread.start()

    def DisableAsyncReadback(self):
        self._energyReadbackEnabled = False

    def Shutdown(self):
        self._energyStopEvent.set()
        
        if self._energyReadbackThread is not None and self._energyReadbackThread.is_alive():
            self._energyReadbackThread.join(timeout=1.0)

    def _ScheduleAsyncReadback(self):
        if not self._energyReadbackConfigured:
            return
        
        if self.frame % self._energyIntervalFrames != 0:
            return

        with self._energyStateLock:
            slot = self._energyWriteSlot

            if self._energySlotFrames[slot] != -1:
                return

            self._energySourceBuffer.copy_to(self._energyReadbackBuffers[slot], size=self._energySampleSize)
            self._energySlotFrames[slot] = self.frame
            self._energyWriteSlot = (slot + 1) % len(self._energyReadbackBuffers)

    def _AsyncReadbackLoop(self):
        while not self._energyStopEvent.is_set():
            slot = self._GetReadyReadbackSlot()

            if slot == -1:
                self._energyStopEvent.wait(0.01)
                continue

            with self._energyStateLock:
                frame = self._energySlotFrames[slot]

            payload = self._energyReadbackBuffers[slot].readback(self._energySampleSize)
            
            with self._energyStateLock:
                self._energySlotFrames[slot] = -1
            
            self._energySamples.put((frame, payload))

    def _GetReadyReadbackSlot(self) -> int:
        if not self._energyReadbackConfigured:
            return -1

        threshold = self.frame - self._energyIntervalFrames * self._energyLagSamples

        candidate = -1
        oldestFrame = None

        with self._energyStateLock:
            for i, sampleFrame in enumerate(self._energySlotFrames):
                if sampleFrame == -1 or sampleFrame > threshold:
                    continue

                if oldestFrame is None or sampleFrame < oldestFrame:
                    oldestFrame = sampleFrame
                    candidate = i

        return candidate

    def GetAsyncReadbackSamples(self, maxSamples: int = 0):
        samples = []

        while True:
            if maxSamples > 0 and len(samples) >= maxSamples:
                break

            try:
                samples.append(self._energySamples.get_nowait())
            except Empty:
                break

        return samples

    def GetLatestAsyncReadbackFloat(self):
        latest = None
        
        for sample in self.GetAsyncReadbackSamples():
            latest = sample

        if latest is None:
            return None

        frame, payload = latest
        value = struct.unpack('f', payload[:4])[0]
        return frame, value

    def GetLatestAsyncReadbackEnergies(self):
        latest = None
        
        for sample in self.GetAsyncReadbackSamples():
            latest = sample

        if latest is None:
            return None

        frame, payload = latest
        partial = np.frombuffer(payload, dtype=np.dtype([('energy', np.float64, (4,)), ('counts', np.uint32, (4,))]))
        kinetic, ljPotential, wallPotential, gravityPotential = partial['energy'].sum(axis=0)
        heavyBelow, lightAbove, heavyCount, lightCount = partial['counts'].sum(axis=0)
        potential = ljPotential + wallPotential + gravityPotential
        
        return (frame, float(kinetic), float(potential), float(kinetic + potential), float(ljPotential), float(wallPotential), float(gravityPotential), int(heavyBelow), int(lightAbove), int(heavyCount), int(lightCount))
