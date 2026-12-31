import csv
import time
from threading import Event, Thread

from pathlib import Path
from typing import Tuple

from Types import Particles
from computeEngine import ComputeEngine
from renderEngine import RenderEngine

RunsDirectory = Path('Runs')

def CreateRunDirectory(subdirectory: str) -> Tuple[Path, int]:
    RunsDirectory.mkdir(parents=True, exist_ok=True)

    highestIndex = 0
    for existingDirectory in RunsDirectory.iterdir():
        if not existingDirectory.name.startswith(subdirectory):
            continue

        suffix = existingDirectory.name[len(subdirectory):]
        if suffix == '':
            highestIndex = max(highestIndex, 1)
        elif suffix.isdecimal():
            highestIndex = max(highestIndex, int(suffix))

    while True:
        runDirectory = RunsDirectory / f'{subdirectory}{highestIndex + 1}'
        try:
            runDirectory.mkdir()
        except FileExistsError:
            highestIndex += 1
            continue
        return runDirectory, highestIndex

if __name__ == "__main__":
    dt = 0.0005

    # m_h = 3
    m_h = 7
    sigma_h = 1.1
    epsilon_h = 1

    m_l = 1
    sigma_l = 1.2
    epsilon_l = 1

    gravity = (0, -12.44)
    # gravity = (0, -15)

    T = 60
    T1 = 0.0
    T2 = 0.0
    maxEnergy = 60.0

    a = 500
    b = 100

    xmin, xmax, ymin, ymax = -.5 * a, .5 * a, -.5 * b, .5 * b
    interface = 0.0

    runDirectory, index = CreateRunDirectory('mass')

    particles = Particles((xmin, xmax, ymin, ymax), maxSigma=max(sigma_h, sigma_l))

    spacing = particles.maxSigma * 0.8
    margin = 1 * spacing

    lower = Particles.GridRegion(xmin, xmax, ymin + margin, interface - spacing / 2, spacing)
    upper = Particles.GridRegion(xmin, xmax, interface + spacing / 2, ymax - margin, spacing)

    particles.AddParticles(lower, mass=m_l, sigma=sigma_l, epsilon=epsilon_l, id=2, T=T1)
    particles.AddParticles(upper, mass=m_h, sigma=sigma_h, epsilon=epsilon_h, id=1, T=T2)

    particles.InitializeVelocities(T=T, maxEnergy=maxEnergy)

    positions = particles.Get()
    print(f"Initialized {len(positions)} particles.")
    
    snapshotIntervalFrames = 1000

    with (runDirectory / 'parameters.txt').open('w') as parametersFile:
        parametersFile.write(f"dt = {dt}\n")
        parametersFile.write(f"m_h = {m_h}\n")
        parametersFile.write(f"sigma_h = {sigma_h}\n")
        parametersFile.write(f"m_l = {m_l}\n")
        parametersFile.write(f"sigma_l = {sigma_l}\n")
        parametersFile.write(f"epsilon = {epsilon_h}\n")
        parametersFile.write(f"gravity = {gravity}\n")
        parametersFile.write(f"T = {T}\n")
        parametersFile.write(f"T1 = {T1}\n")
        parametersFile.write(f"T2 = {T2}\n")
        parametersFile.write(f"maxEnergy = {maxEnergy}\n")
        parametersFile.write(f"a = {a}\n")
        parametersFile.write(f"b = {b}\n")
        parametersFile.write(f"xmin, xmax, ymin, ymax = {xmin}, {xmax}, {ymin}, {ymax}\n")
        parametersFile.write(f"interface = {interface}\n")

    shutdownEvent = Event()

    def Dispatch():
        nextStep = time.perf_counter()

        with (runDirectory / f'data_{index}.csv').open('w', newline='') as energyFile:
            dataWriter = csv.writer(energyFile)
            dataWriter.writerow(('frame', 'time', 'kinetic', 'potential', 'total', 'potential_lj', 'potential_wall', 'potential_gravity', 'heavy_below_interface', 'light_above_interface', 'heavy_particle_count', 'light_particle_count'))

            while not shutdownEvent.is_set():
                computeEngine.Dispatch()

                sample = computeEngine.GetLatestAsyncReadbackEnergies()
                
                if sample is not None:
                    (frame, kineticEnergy, potentialEnergy, totalEnergy, ljPotential, wallPotential, gravityPotential, heavyBelow, lightAbove, heavyCount, lightCount) = sample
                    dataWriter.writerow((frame, frame * dt, kineticEnergy, potentialEnergy, totalEnergy, ljPotential, wallPotential, gravityPotential, heavyBelow, lightAbove, heavyCount, lightCount))

                nextStep += dt
                sleepTime = nextStep - time.perf_counter()

                if sleepTime > 0:
                    time.sleep(sleepTime)

    computeEngine = ComputeEngine(particles, dt, gravity, interfaceY=interface)

    computeThread = Thread(target=Dispatch, daemon=True)
    computeThread.start()

    renderEngine = RenderEngine(particles, (xmin, xmax, ymin, ymax), computeEngine, print=True, runDirectory=runDirectory, snapshotIntervalFrames=snapshotIntervalFrames)
    renderEngine.RenderLoop()

    shutdownEvent.set()
    computeThread.join()