// Struct-size ground truth for the hand-written Rust FFI mirrors.
//
// Each function returns the C compiler's sizeof for a type mirrored in
// src/lib.rs; the Rust tests assert `size_of::<T>()` matches. This catches
// field-order/padding/pointer-width drift on EVERY target we compile for
// (wasm32 has 4-byte pointers, hosts have 8 — the mirrors use Rust pointer
// types precisely so both agree).

#include "box3d/box3d.h"

#include <stddef.h>
#include <stdint.h>

#define B3DSYS_SIZEOF( T )                                                                                                       \
	int32_t b3dsys_sizeof_##T( void )                                                                                            \
	{                                                                                                                            \
		return (int32_t)sizeof( T );                                                                                             \
	}

B3DSYS_SIZEOF( b3Vec3 )
B3DSYS_SIZEOF( b3Quat )
B3DSYS_SIZEOF( b3Transform )
B3DSYS_SIZEOF( b3AABB )
B3DSYS_SIZEOF( b3Plane )
B3DSYS_SIZEOF( b3WorldId )
B3DSYS_SIZEOF( b3BodyId )
B3DSYS_SIZEOF( b3ShapeId )
B3DSYS_SIZEOF( b3Capacity )
B3DSYS_SIZEOF( b3WorldDef )
B3DSYS_SIZEOF( b3BodyDef )
B3DSYS_SIZEOF( b3Filter )
B3DSYS_SIZEOF( b3SurfaceMaterial )
B3DSYS_SIZEOF( b3ShapeDef )
B3DSYS_SIZEOF( b3Sphere )
B3DSYS_SIZEOF( b3Capsule )
B3DSYS_SIZEOF( b3HullData )
B3DSYS_SIZEOF( b3BoxHull )
B3DSYS_SIZEOF( b3ContactEvents )
B3DSYS_SIZEOF( b3ContactBeginTouchEvent )
B3DSYS_SIZEOF( b3ContactEndTouchEvent )
B3DSYS_SIZEOF( b3ContactHitEvent )

// Where each field is, in the order of the struct. A size alone would not notice
// two fields of the same type that swapped places.

#define B3DSYS_OFFSETS( T, ... )                                                                                                 \
	int32_t b3dsys_offsets_##T( int32_t i )                                                                                      \
	{                                                                                                                            \
		static const int32_t offsets[] = { __VA_ARGS__ };                                                                        \
		return i < (int32_t)( sizeof( offsets ) / sizeof( offsets[0] ) ) ? offsets[i] : -1;                                      \
	}

B3DSYS_OFFSETS( b3Capacity,
	offsetof( b3Capacity, staticShapeCount ),
	offsetof( b3Capacity, dynamicShapeCount ),
	offsetof( b3Capacity, staticBodyCount ),
	offsetof( b3Capacity, dynamicBodyCount ),
	offsetof( b3Capacity, contactCount ) )

B3DSYS_OFFSETS( b3WorldDef,
	offsetof( b3WorldDef, gravity ),
	offsetof( b3WorldDef, restitutionThreshold ),
	offsetof( b3WorldDef, restitutionIterations ),
	offsetof( b3WorldDef, enableRestitutionPropagation ),
	offsetof( b3WorldDef, hitEventThreshold ),
	offsetof( b3WorldDef, contactHertz ),
	offsetof( b3WorldDef, contactDampingRatio ),
	offsetof( b3WorldDef, contactSpeed ),
	offsetof( b3WorldDef, maximumLinearSpeed ),
	offsetof( b3WorldDef, isotropicInertiaTolerance ),
	offsetof( b3WorldDef, frictionCallback ),
	offsetof( b3WorldDef, restitutionCallback ),
	offsetof( b3WorldDef, enableSleep ),
	offsetof( b3WorldDef, enableContinuous ),
	offsetof( b3WorldDef, workerCount ),
	offsetof( b3WorldDef, enqueueTask ),
	offsetof( b3WorldDef, finishTask ),
	offsetof( b3WorldDef, userTaskContext ),
	offsetof( b3WorldDef, userData ),
	offsetof( b3WorldDef, createDebugShape ),
	offsetof( b3WorldDef, destroyDebugShape ),
	offsetof( b3WorldDef, userDebugShapeContext ),
	offsetof( b3WorldDef, capacity ),
	offsetof( b3WorldDef, internalValue ) )

B3DSYS_OFFSETS( b3BodyDef,
	offsetof( b3BodyDef, type ),
	offsetof( b3BodyDef, position ),
	offsetof( b3BodyDef, rotation ),
	offsetof( b3BodyDef, linearVelocity ),
	offsetof( b3BodyDef, angularVelocity ),
	offsetof( b3BodyDef, linearDamping ),
	offsetof( b3BodyDef, angularDamping ),
	offsetof( b3BodyDef, gravityScale ),
	offsetof( b3BodyDef, sleepThreshold ),
	offsetof( b3BodyDef, safetyFactor ),
	offsetof( b3BodyDef, name ),
	offsetof( b3BodyDef, userData ),
	offsetof( b3BodyDef, fixedRotation ),
	offsetof( b3BodyDef, enableSleep ),
	offsetof( b3BodyDef, isAwake ),
	offsetof( b3BodyDef, isBullet ),
	offsetof( b3BodyDef, isEnabled ),
	offsetof( b3BodyDef, allowFastRotation ),
	offsetof( b3BodyDef, enableContactRecycling ),
	offsetof( b3BodyDef, internalValue ) )

B3DSYS_OFFSETS( b3Filter,
	offsetof( b3Filter, categoryBits ),
	offsetof( b3Filter, maskBits ),
	offsetof( b3Filter, groupIndex ) )

B3DSYS_OFFSETS( b3SurfaceMaterial,
	offsetof( b3SurfaceMaterial, friction ),
	offsetof( b3SurfaceMaterial, restitution ),
	offsetof( b3SurfaceMaterial, rollingResistance ),
	offsetof( b3SurfaceMaterial, tangentVelocity ),
	offsetof( b3SurfaceMaterial, userMaterialId ),
	offsetof( b3SurfaceMaterial, customColor ),
	offsetof( b3SurfaceMaterial, padding ) )

B3DSYS_OFFSETS( b3ShapeDef,
	offsetof( b3ShapeDef, name ),
	offsetof( b3ShapeDef, userData ),
	offsetof( b3ShapeDef, materials ),
	offsetof( b3ShapeDef, materialCount ),
	offsetof( b3ShapeDef, baseMaterial ),
	offsetof( b3ShapeDef, density ),
	offsetof( b3ShapeDef, explosionScale ),
	offsetof( b3ShapeDef, filter ),
	offsetof( b3ShapeDef, enableCustomFiltering ),
	offsetof( b3ShapeDef, isSensor ),
	offsetof( b3ShapeDef, enableSensorEvents ),
	offsetof( b3ShapeDef, enableContactEvents ),
	offsetof( b3ShapeDef, enableHitEvents ),
	offsetof( b3ShapeDef, enablePreSolveEvents ),
	offsetof( b3ShapeDef, invokeContactCreation ),
	offsetof( b3ShapeDef, updateBodyMass ),
	offsetof( b3ShapeDef, enableSpeculativeContact ),
	offsetof( b3ShapeDef, internalValue ) )

B3DSYS_OFFSETS( b3HullData,
	offsetof( b3HullData, version ),
	offsetof( b3HullData, hash ),
	offsetof( b3HullData, aabb ),
	offsetof( b3HullData, surfaceArea ),
	offsetof( b3HullData, volume ),
	offsetof( b3HullData, innerRadius ),
	offsetof( b3HullData, center ),
	offsetof( b3HullData, centralInertia ),
	offsetof( b3HullData, vertexCount ),
	offsetof( b3HullData, vertexOffset ),
	offsetof( b3HullData, pointOffset ),
	offsetof( b3HullData, edgeCount ),
	offsetof( b3HullData, edgeOffset ),
	offsetof( b3HullData, faceCount ),
	offsetof( b3HullData, planeOffset ),
	offsetof( b3HullData, faceOffset ),
	offsetof( b3HullData, soaVertexOffset ),
	offsetof( b3HullData, soaNormalOffset ),
	offsetof( b3HullData, edgeCosineOffset ),
	offsetof( b3HullData, byteCount ),
	offsetof( b3HullData, padding ) )

B3DSYS_OFFSETS( b3BoxHull,
	offsetof( b3BoxHull, base ),
	offsetof( b3BoxHull, boxVertices ),
	offsetof( b3BoxHull, boxPoints ),
	offsetof( b3BoxHull, boxEdges ),
	offsetof( b3BoxHull, boxPlanes ),
	offsetof( b3BoxHull, boxFaces ),
	offsetof( b3BoxHull, padding ),
	offsetof( b3BoxHull, vx ),
	offsetof( b3BoxHull, vy ),
	offsetof( b3BoxHull, vz ),
	offsetof( b3BoxHull, nx ),
	offsetof( b3BoxHull, ny ),
	offsetof( b3BoxHull, nz ),
	offsetof( b3BoxHull, edgeCosines ) )

B3DSYS_OFFSETS( b3ContactHitEvent,
	offsetof( b3ContactHitEvent, shapeIdA ),
	offsetof( b3ContactHitEvent, shapeIdB ),
	offsetof( b3ContactHitEvent, contactId ),
	offsetof( b3ContactHitEvent, point ),
	offsetof( b3ContactHitEvent, normal ),
	offsetof( b3ContactHitEvent, approachSpeed ),
	offsetof( b3ContactHitEvent, linearVelocityA ),
	offsetof( b3ContactHitEvent, angularVelocityA ),
	offsetof( b3ContactHitEvent, linearVelocityB ),
	offsetof( b3ContactHitEvent, angularVelocityB ),
	offsetof( b3ContactHitEvent, userMaterialIdA ),
	offsetof( b3ContactHitEvent, userMaterialIdB ) )

B3DSYS_OFFSETS( b3ContactEvents,
	offsetof( b3ContactEvents, beginEvents ),
	offsetof( b3ContactEvents, endEvents ),
	offsetof( b3ContactEvents, hitEvents ),
	offsetof( b3ContactEvents, beginCount ),
	offsetof( b3ContactEvents, endCount ),
	offsetof( b3ContactEvents, hitCount ) )

B3DSYS_OFFSETS( b3ContactId,
	offsetof( b3ContactId, index1 ),
	offsetof( b3ContactId, world0 ),
	offsetof( b3ContactId, padding ),
	offsetof( b3ContactId, generation ) )
