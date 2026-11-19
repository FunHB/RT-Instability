struct Particle {
    float mass;
    float2 position;
    float2 velocity;
    float2 force;
    uint id;
    float sigma;
    float epsilon;
};

struct RenderParticle {
    float2 position;
    uint id;
};

cbuffer Config : register(b0) {
    int n;
    uint2 gridSize;
    uint padding;
    float2 gravity;
};

StructuredBuffer<Particle> Particles : register(t0);
RWStructuredBuffer<RenderParticle> RenderParticles : register(u0);

[numthreads(128, 1, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID) {
    uint index = dispatchThreadID.x;

    if (index >= (uint)n) return;

    Particle particle = Particles[index];

    RenderParticle renderParticle;
    renderParticle.position = particle.position;
    renderParticle.id = particle.id;

    RenderParticles[index] = renderParticle;
}
