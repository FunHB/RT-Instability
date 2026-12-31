cbuffer Config : register(b0) {
    uint groupCount;
    float initialReferenceY;
    float initialCenterOfMassY;
}

StructuredBuffer<double2> PartialCenterOfMass : register(t0);
RWStructuredBuffer<float> ReferencePlane : register(u0);

[numthreads(1, 1, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID) {
    double2 centerOfMass = double2(0.0, 0.0);

    for (uint i = 0; i < groupCount; ++i) {
        centerOfMass += PartialCenterOfMass[i];
    }

    float currentCenterOfMassY = (float)(centerOfMass.y / centerOfMass.x);
    ReferencePlane[0] = initialReferenceY + (currentCenterOfMassY - initialCenterOfMassY);
}
