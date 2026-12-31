struct Particle {
    float mass;
    float2 position;
    float2 velocity;
    float2 force;
    uint id;
    float sigma;
    float epsilon;
};

cbuffer Config : register(b0) {
    int n;
    uint2 gridSize;
    uint padding;
    float2 gravity;
}

cbuffer Boundaries : register(b1) {
    float4 bounds;
}

StructuredBuffer<Particle> Particles : register(t0);
RWStructuredBuffer<double2> PartialCenterOfMass : register(u0);

groupshared double2 CenterOfMassScan[128];

bool IsOutOfBounds(float2 position) {
    return (
        position.x < bounds.x ||
        position.x > bounds.y ||
        position.y < bounds.z ||
        position.y > bounds.w
    );
}

[numthreads(128, 1, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID, uint3 groupThreadID : SV_GroupThreadID, uint3 groupID : SV_GroupID) {
    uint Index = dispatchThreadID.x;
    uint lane = groupThreadID.x;
    double2 weightedPosition = double2(0.0, 0.0);

    if (Index < (uint)n) {
        Particle particle = Particles[Index];
        if (!IsOutOfBounds(particle.position)) {
            weightedPosition = double2(
                (double)particle.mass,
                (double)particle.mass * (double)particle.position.y
            );
        }
    }

    CenterOfMassScan[lane] = weightedPosition;
    GroupMemoryBarrierWithGroupSync();

    for (uint stride = 64; stride > 0; stride >>= 1) {
        if (lane < stride) CenterOfMassScan[lane] += CenterOfMassScan[lane + stride];
        GroupMemoryBarrierWithGroupSync();
    }

    if (lane == 0) PartialCenterOfMass[groupID.x] = CenterOfMassScan[0];
}
