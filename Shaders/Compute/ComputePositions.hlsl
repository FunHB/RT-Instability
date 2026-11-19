struct Particle {
    float mass;
    float2 position;
    float2 velocity;
    float2 force;
    uint id;
    float sigma;
    float epsilon;
};

struct TimeData {
    uint frame;
    float dt;
};

cbuffer Config : register(b0) {
    int n;
    uint2 gridSize;
    uint padding;
    float2 gravity;
}

cbuffer Boundaries : register(b1) {
    float4 bounds; // x=minX, y=maxX, z=minY, w=maxY
}

#define DesiredEnergy 60 * n 

RWStructuredBuffer<Particle> Particles : register(u0);

StructuredBuffer<TimeData> Time : register(t0);

StructuredBuffer<float> Energy : register(t1);

void ComputeX(inout Particle particle, TimeData timeData) {
    float a = timeData.dt * 0.5 / particle.mass;
    particle.position += timeData.dt * (particle.velocity + a * particle.force);
}

void ComputeV(inout Particle particle, TimeData timeData) {
    float a = timeData.dt * 0.5 / particle.mass;
    particle.velocity += a * particle.force;
}

void ApplyPeriodicBoundary(inout Particle particle) {
    float width = bounds.y - bounds.x;
    particle.position.x = bounds.x + fmod(particle.position.x - bounds.x + width, width);
}

[numthreads(128, 1, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID) {
    uint Index = dispatchThreadID.x;

    if (Index >= (uint)n) return;

    Particle particle = Particles[Index];
    TimeData timeData = Time[0];

    ComputeX(particle, timeData);

    ApplyPeriodicBoundary(particle);

    ComputeV(particle, timeData);

    if (Time[0].frame % 1000 == 0) {
        float totalEnergy = Energy[0];
        // Particles[Index].velocity *= sqrt(DesiredEnergy / max(totalEnergy, 1e-20));
    }

    Particles[Index] = particle;
}
