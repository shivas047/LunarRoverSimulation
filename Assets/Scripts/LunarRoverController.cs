using System;
using System.Globalization;
using System.IO;
using UnityEngine;
#if ENABLE_INPUT_SYSTEM
using UnityEngine.InputSystem;
#endif

namespace LunarRoverSim
{
    public enum RoverControlMode
    {
        Autonomous,
        Manual
    }

    public enum SimulationRunState
    {
        Running,
        Paused
    }

    /// <summary>
    /// Physically grounded 6-wheel lunar rover controller driving strictly on the
    /// reconstructed LuSNAR terrain chunks (Reconstructed_LuSNAR_Terrain).
    ///
    /// Features:
    ///   - Rocker-bogie wheel raycast suspension strictly filtering Reconstructed_LuSNAR_Terrain
    ///     colliders (never grounding on placeholder Plane skirts or obstacle rocks)
    ///   - Physical reconstructed-terrain boundary guard preventing driving off mesh edges
    ///   - Autonomous command execution (FORWARD/LEFT/RIGHT/REVERSE/STOP) with tight
    ///     in-place pivot turns for serpentine row-end U-turns and close-rock escape
    ///   - Manual WASD/Arrow + Space control strictly isolated from AI overrides
    /// </summary>
    public class LunarRoverController : MonoBehaviour
    {
        [Header("Mode & State")]
        public RoverControlMode controlMode = RoverControlMode.Autonomous;
        public SimulationRunState runState = SimulationRunState.Running;

        [Header("Kinematics (Lunar Rover Scale)")]
        public float forwardSpeedMps = 2.00f;
        public float maxSafeForwardSpeedMps = 2.60f;
        public float reverseSpeedMps = 1.10f;
        public float turnSpeedMps = 1.10f;
        public float turnRateDegPerSec = 58.0f;
        public float accelRate = 4.2f;
        public float wheelRadiusM = 0.24f;
        public float maxSteerAngleDeg = 24.0f;

        [Header("Terrain Grounding & Suspension (Reconstructed LuSNAR Only)")]
        public Transform reconstructedTerrainRoot;
        public LayerMask terrainLayerMask = ~0;
        public float chassisGroundClearanceM = 0.42f;
        public float raycastStartHeightM = 3.0f;
        public float raycastMaxDistM = 10.0f;
        public float groundFollowSmooth = 8.0f;
        public float maxTiltDeg = 28.0f;

        [Header("Safety Bumper & Terrain Boundary Guard")]
        public bool enableSafetyBumper = true;
        public bool enableTerrainBoundaryGuard = true;
        public float bumperStopDistanceM = 1.15f;
        public float rearBumperStopDistanceM = 0.90f;
        public float bumperScanRangeM = 6.0f;
        public float boundaryProbeAheadM = 0.95f;

        [Header("Solid 3D Collision Physics (Always Active)")]
        public float collisionSkinWidthM = 0.06f;
        public Vector3 roverColliderCenter = new Vector3(0f, 0.14f, 0f);
        public Vector3 roverColliderSize = new Vector3(1.50f, 0.64f, 1.90f);
        public string collisionLogPath = @"C:\LunarData\logs\collision_events.jsonl";
        public float collisionLogCooldownSec = 0.50f;

        [Header("Wheel & Suspension References (Auto-populated by Builder)")]
        public Transform[] wheelMeshes = new Transform[6];        // FL, ML, RL, FR, MR, RR
        public Transform[] wheelSteerPivots = new Transform[6];   // FL, ML, RL, FR, MR, RR

        [Header("Spawn Pose")]
        public Vector3 spawnPositionUnity = new Vector3(0.0f, 0.4407f, 3.0f);
        public Vector3 spawnEulerUnity = Vector3.zero;

        // Live telemetry
        public string ActiveCommand { get; private set; } = "STOP";
        public string ActiveCommandReason { get; private set; } = "Initialized";
        public string ActiveSpeedMode { get; private set; } = "STOP";
        public float CurrentSpeedMps { get; private set; }
        public float CurrentYawRateDeg { get; private set; }
        public float CurrentTerrainSlopeDeg { get; private set; }
        public bool IsGrounded { get; private set; }
        public bool GroundedOnReconstructedTerrain { get; private set; }
        public string CurrentTerrainChunk { get; private set; } = "UNKNOWN";
        public bool BumperBlocked { get; private set; }
        public bool RearBumperBlocked { get; private set; }
        public float BumperObstacleDistanceM { get; private set; } = -1f;
        public string BumperObstacleName { get; private set; } = "NONE";
        public bool BoundaryBlocked { get; private set; }
        public bool PivotInPlaceRequested { get; private set; }
        public float DistanceTravelledM { get; private set; }

        // Solid collision diagnostics
        public bool IsColliding { get; private set; }
        public string CollisionStateText { get; private set; } = "CLEAR";
        public int CollisionCount { get; private set; }
        public string LastCollisionObject { get; private set; } = "NONE";
        public string LastCollisionEventSummary { get; private set; } = "None";
        public float LastCollisionTimeSec { get; private set; } = -1f;
        public Vector3 LastCollisionContactUnity { get; private set; }

        private Rigidbody _rb;
        private BoxCollider _chassisCollider;
        private readonly Collider[] _overlapCols = new Collider[32];
        private float _lastCollisionLogRealtime = -10f;
        private string _lastLoggedCollisionKey = "";
        private bool _physxContactActive;
        private string _physxContactName = "";
        private Vector3 _physxContactPoint;

        private string _autonomousCommand = "STOP";
        private string _autonomousReason = "Awaiting Python AI connection";
        private bool _autonomousPivot;
        private float _autonomousRecommendedSpeedMps = -1f;
        private float _autonomousSteerRatio;
        private string _autonomousSpeedMode = "STOP";
        private bool _autonomousHasLookahead;
        private float _autonomousLookaheadX;
        private float _autonomousLookaheadZ;
        private float _wheelSpinDeg;
        private float _currentSteerDeg;
        private readonly Vector3[] _wheelRestLocalPos = new Vector3[6];
        private bool _restPosCached;
        private readonly RaycastHit[] _rayHits = new RaycastHit[24];
        private Vector3 _lastOdomPos;

        private void Awake()
        {
            CacheWheelRestPositions();
            EnsureSolidRoverPhysics();
            ResolveReconstructedTerrainRoot();
            DisablePlaceholderSkirtIfPresent();
            EnsureStaticRockMeshColliders();
            if (spawnPositionUnity == Vector3.zero)
            {
                spawnPositionUnity = transform.position;
                spawnEulerUnity = transform.eulerAngles;
            }
            _lastOdomPos = transform.position;
        }

        private void Start()
        {
            EnsureSolidRoverPhysics();
            ResolveReconstructedTerrainRoot();
            DisablePlaceholderSkirtIfPresent();
            EnsureStaticRockMeshColliders();
            SnapToTerrainImmediate();
            Physics.SyncTransforms();
            _lastOdomPos = transform.position;
        }

        /// <summary>
        /// Ensures the rover carries a properly sized chassis+wheel-track BoxCollider and
        /// continuous-speculative kinematic Rigidbody so solid collisions and depenetration work reliably.
        /// </summary>
        public void EnsureSolidRoverPhysics()
        {
            _rb = GetComponent<Rigidbody>();
            if (_rb == null) _rb = gameObject.AddComponent<Rigidbody>();
            _rb.isKinematic = true;
            _rb.useGravity = false;
            _rb.interpolation = RigidbodyInterpolation.Interpolate;
            _rb.collisionDetectionMode = CollisionDetectionMode.ContinuousSpeculative;

            _chassisCollider = GetComponent<BoxCollider>();
            if (_chassisCollider == null) _chassisCollider = gameObject.AddComponent<BoxCollider>();
            _chassisCollider.enabled = true;
            _chassisCollider.isTrigger = false;
            _chassisCollider.center = roverColliderCenter;
            _chassisCollider.size = roverColliderSize;
        }

        /// <summary>
        /// Guarantees that every static simulated rock in the scene uses an accurate, enabled,
        /// non-trigger, non-convex MeshCollider matching its visible MeshFilter rather than an
        /// oversized SphereCollider. Safe to call in both Play Mode and EditMode tests.
        /// </summary>
        public static int EnsureStaticRockMeshColliders()
        {
            int upgraded = 0;
            var filters = FindObjectsByType<MeshFilter>(FindObjectsSortMode.None);
            for (int i = 0; i < filters.Length; i++)
            {
                MeshFilter mf = filters[i];
                if (mf == null || mf.sharedMesh == null) continue;
                GameObject go = mf.gameObject;
                if (!go.name.StartsWith("Simulated_Rock", StringComparison.OrdinalIgnoreCase)) continue;

                // Dynamic rocks with non-kinematic rigidbodies must keep convex colliders
                Rigidbody rb = go.GetComponent<Rigidbody>();
                bool isDynamic = rb != null && !rb.isKinematic;

                SphereCollider oldSphere = go.GetComponent<SphereCollider>();
                if (oldSphere != null)
                {
                    if (Application.isPlaying) Destroy(oldSphere);
                    else DestroyImmediate(oldSphere);
                    upgraded++;
                }

                MeshCollider mc = go.GetComponent<MeshCollider>();
                if (mc == null)
                {
                    mc = go.AddComponent<MeshCollider>();
                    upgraded++;
                }
                mc.sharedMesh = mf.sharedMesh;
                mc.convex = isDynamic;
                mc.isTrigger = false;
                mc.enabled = true;
            }
            return upgraded;
        }

        private void ResolveReconstructedTerrainRoot()
        {
            if (reconstructedTerrainRoot != null) return;
            var loader = FindFirstObjectByType<LunarTerrainLoader>();
            if (loader != null)
            {
                reconstructedTerrainRoot = loader.transform;
                return;
            }
            var go = GameObject.Find("Reconstructed_LuSNAR_Terrain");
            if (go != null)
                reconstructedTerrainRoot = go.transform;
        }

        private static void DisablePlaceholderSkirtIfPresent()
        {
            // Simulated_Surrounding_Regolith_Skirt is an artificial flat Plane with zero code
            // dependencies; disable its collider and visibility so the rover explores strictly
            // on the actual reconstructed LuSNAR terrain chunks.
            var skirt = GameObject.Find("Simulated_Surrounding_Regolith_Skirt");
            if (skirt != null)
            {
                var col = skirt.GetComponent<Collider>();
                if (col != null) col.enabled = false;
                skirt.SetActive(false);
            }
        }

        private bool IsReconstructedTerrainTransform(Transform t)
        {
            if (t == null || t.IsChildOf(transform)) return false;
            if (reconstructedTerrainRoot != null)
                return t.IsChildOf(reconstructedTerrainRoot);
            string n = t.name;
            if (n.StartsWith("Simulated_", StringComparison.Ordinal)) return false;
            return n.StartsWith("lunar_chunk_", StringComparison.Ordinal);
        }

        private bool RaycastReconstructedTerrain(Vector3 origin, Vector3 dir, float maxDist, out RaycastHit bestHit)
        {
            bestHit = default;
            int count = Physics.RaycastNonAlloc(origin, dir, _rayHits, maxDist, terrainLayerMask, QueryTriggerInteraction.Ignore);
            bool found = false;
            float bestDist = float.MaxValue;
            for (int i = 0; i < count; i++)
            {
                RaycastHit h = _rayHits[i];
                if (!IsReconstructedTerrainTransform(h.transform)) continue;
                if (h.distance < bestDist)
                {
                    bestDist = h.distance;
                    bestHit = h;
                    found = true;
                }
            }
            return found;
        }

        private bool HasReconstructedGroundAt(Vector3 worldPos)
        {
            Vector3 start = new Vector3(worldPos.x, transform.position.y + raycastStartHeightM, worldPos.z);
            if (!RaycastReconstructedTerrain(start, Vector3.down, raycastMaxDistM, out RaycastHit hit))
                return false;
            // Reject steep sheer boulder walls (> 36 deg) or vertical drops (> 0.95m) as drivable ground
            float slope = Vector3.Angle(hit.normal, Vector3.up);
            float dy = Mathf.Abs(hit.point.y - (transform.position.y - chassisGroundClearanceM));
            return slope <= 36.0f && dy <= 0.95f;
        }

        /// <summary>
        /// Probes 3 laterally spaced points across the rover's wheel track and requires >= 2 hits
        /// on Reconstructed_LuSNAR_Terrain, preventing tiny single-camera mesh slits from falsely
        /// halting motion while reliably blocking true outer terrain boundaries.
        /// </summary>
        private bool HasSufficientReconstructedGround(Vector3 centerWorldPos)
        {
            int ok = 0;
            if (HasReconstructedGroundAt(centerWorldPos)) ok++;
            if (HasReconstructedGroundAt(centerWorldPos + transform.right * 0.50f)) ok++;
            if (HasReconstructedGroundAt(centerWorldPos - transform.right * 0.50f)) ok++;
            return ok >= 2;
        }

        private void CacheWheelRestPositions()
        {
            if (_restPosCached) return;
            for (int i = 0; i < wheelSteerPivots.Length; i++)
            {
                if (wheelSteerPivots[i] != null)
                    _wheelRestLocalPos[i] = wheelSteerPivots[i].localPosition;
            }
            _restPosCached = true;
        }

        /// <summary>
        /// Accepts autonomous navigation commands from Python AI:
        /// FORWARD | LEFT | RIGHT | REVERSE | STOP, plus optional terrain-adaptive speed
        /// recommendation and smooth proportional arc steering ratio [-1, +1].
        /// Never overrides ActiveCommand while controlMode == Manual.
        /// </summary>
        public void SetAutonomousCommand(
            string command,
            string reason,
            bool pivotInPlace = false,
            float recommendedSpeedMps = -1f,
            float steerRatio = 0f,
            string speedMode = "NORMAL",
            bool hasLookahead = false,
            float lookaheadX = 0f,
            float lookaheadZ = 0f)
        {
            string norm = string.IsNullOrEmpty(command) ? "STOP" : command.Trim().ToUpperInvariant();
            if (norm != "FORWARD" && norm != "LEFT" && norm != "RIGHT" && norm != "REVERSE" && norm != "STOP")
                norm = "STOP";

            _autonomousCommand = norm;
            _autonomousReason = string.IsNullOrEmpty(reason) ? "No explanation provided" : reason;
            _autonomousPivot = pivotInPlace;
            _autonomousRecommendedSpeedMps = recommendedSpeedMps;
            _autonomousSteerRatio = Mathf.Clamp(steerRatio, -1f, 1f);
            _autonomousSpeedMode = string.IsNullOrEmpty(speedMode) ? "NORMAL" : speedMode.ToUpperInvariant();
            _autonomousHasLookahead = hasLookahead && !float.IsNaN(lookaheadX) && !float.IsNaN(lookaheadZ);
            _autonomousLookaheadX = lookaheadX;
            _autonomousLookaheadZ = lookaheadZ;

            if (controlMode == RoverControlMode.Autonomous)
            {
                ActiveCommand = _autonomousCommand;
                ActiveCommandReason = _autonomousReason;
                PivotInPlaceRequested = _autonomousPivot;
                ActiveSpeedMode = _autonomousSpeedMode;
            }
        }

        public void SetMode(RoverControlMode mode)
        {
            controlMode = mode;
            if (mode == RoverControlMode.Autonomous)
            {
                ActiveCommand = _autonomousCommand;
                ActiveCommandReason = _autonomousReason;
                PivotInPlaceRequested = _autonomousPivot;
            }
        }

        public void ToggleMode()
        {
            SetMode(controlMode == RoverControlMode.Autonomous ? RoverControlMode.Manual : RoverControlMode.Autonomous);
        }

        public void StartSimulation() => runState = SimulationRunState.Running;
        public void PauseSimulation() => runState = SimulationRunState.Paused;

        public void ResetRover()
        {
            EnsureSolidRoverPhysics();
            transform.position = spawnPositionUnity;
            transform.rotation = Quaternion.Euler(spawnEulerUnity);
            CurrentSpeedMps = 0f;
            CurrentYawRateDeg = 0f;
            _currentSteerDeg = 0f;
            DistanceTravelledM = 0f;
            BoundaryBlocked = false;
            BumperBlocked = false;
            RearBumperBlocked = false;
            BumperObstacleDistanceM = -1f;
            BumperObstacleName = "NONE";
            IsColliding = false;
            CollisionStateText = "CLEAR";
            _physxContactActive = false;
            _autonomousCommand = "STOP";
            _autonomousReason = "Rover reset to validated starting position on reconstructed LuSNAR terrain";
            _autonomousPivot = false;
            _autonomousSteerRatio = 0f;
            _autonomousRecommendedSpeedMps = -1f;
            _autonomousSpeedMode = "STOP";
            _autonomousHasLookahead = false;
            ActiveCommand = "STOP";
            ActiveCommandReason = _autonomousReason;
            ActiveSpeedMode = "STOP";
            PivotInPlaceRequested = false;
            SnapToTerrainImmediate();
            Physics.SyncTransforms();
            _lastOdomPos = transform.position;
        }

        private void Update()
        {
            if (runState == SimulationRunState.Paused)
            {
                CurrentSpeedMps = Mathf.MoveTowards(CurrentSpeedMps, 0f, accelRate * 2f * Time.deltaTime);
                CurrentYawRateDeg = 0f;
                return;
            }

            float dt = Time.deltaTime;
            if (dt <= 0f) return;

            EnsureSolidRoverPhysics();
            ResolveReconstructedTerrainRoot();

            // Full-width 3D volumetric forward/rear obstacle scans (works for smooth rock domes and steep LuSNAR boulders)
            bool fwdHit = CheckObstacleVolume(forward: true, Mathf.Max(bumperScanRangeM, bumperStopDistanceM + 0.5f),
                out float fwdObsDist, out string fwdObsName, out Vector3 fwdObsPt);
            BumperObstacleDistanceM = fwdHit ? fwdObsDist : -1f;
            BumperObstacleName = fwdHit ? fwdObsName : "NONE";

            // Dynamic speed-scaled emergency bumper stop threshold (always >= bumperStopDistanceM)
            float dynamicBumperStopM = bumperStopDistanceM + Mathf.Max(0f, CurrentSpeedMps) * 0.25f;
            BumperBlocked = fwdHit && fwdObsDist <= dynamicBumperStopM;

            bool rearHit = CheckObstacleVolume(forward: false, rearBumperStopDistanceM + 0.25f,
                out float rearObsDist, out string _, out Vector3 _);
            RearBumperBlocked = rearHit && rearObsDist <= rearBumperStopDistanceM;

            Vector3 flatFwdPre = Vector3.ProjectOnPlane(transform.forward, Vector3.up).normalized;
            if (flatFwdPre.sqrMagnitude < 1e-4f) flatFwdPre = Vector3.forward;
            bool frontGroundOk = !enableTerrainBoundaryGuard || (reconstructedTerrainRoot == null)
                || HasSufficientReconstructedGround(transform.position + flatFwdPre * boundaryProbeAheadM);
            bool rearGroundOk = !enableTerrainBoundaryGuard || (reconstructedTerrainRoot == null)
                || HasSufficientReconstructedGround(transform.position - flatFwdPre * boundaryProbeAheadM);
            BoundaryBlocked = !frontGroundOk;

            float targetSpeed = 0f;
            float targetYaw = 0f;
            float targetSteer = 0f;

            if (controlMode == RoverControlMode.Manual)
            {
                PivotInPlaceRequested = false;
                ActiveSpeedMode = "MANUAL";
                ReadManualInputs(out targetSpeed, out targetYaw, out targetSteer);
            }
            else
            {
                ActiveCommand = _autonomousCommand;
                ActiveCommandReason = _autonomousReason;
                PivotInPlaceRequested = _autonomousPivot;
                ActiveSpeedMode = _autonomousSpeedMode;
                bool pivotNow = _autonomousPivot || (enableSafetyBumper && BumperBlocked) || BoundaryBlocked || IsColliding;

                // Physically safe slope speed cap: automatically slow down on steep real LuSNAR slopes (> 10 deg)
                float slopeCapFactor = Mathf.Lerp(1.0f, 0.55f, Mathf.InverseLerp(10.0f, 24.0f, CurrentTerrainSlopeDeg));
                float safeFwd = _autonomousRecommendedSpeedMps > 0.05f
                    ? Mathf.Min(_autonomousRecommendedSpeedMps, maxSafeForwardSpeedMps)
                    : forwardSpeedMps;
                safeFwd *= slopeCapFactor;
                float safeTurnFwd = _autonomousRecommendedSpeedMps > 0.05f
                    ? Mathf.Min(_autonomousRecommendedSpeedMps, turnSpeedMps * 1.15f)
                    : turnSpeedMps;
                safeTurnFwd *= slopeCapFactor;

                // Slow down proactively if volumetric bumper scan sees a rock within 3.0 m
                if (enableSafetyBumper && fwdHit && fwdObsDist < 3.0f)
                {
                    float proxCap = Mathf.Lerp(0.55f, 1.35f, Mathf.InverseLerp(dynamicBumperStopM, 3.0f, fwdObsDist));
                    safeFwd = Mathf.Min(safeFwd, proxCap);
                    safeTurnFwd = Mathf.Min(safeTurnFwd, Mathf.Min(proxCap, 0.85f));
                }

                switch (ActiveCommand)
                {
                    case "FORWARD":
                        targetSpeed = safeFwd;
                        // 60 Hz closed-loop Pure-Pursuit lookahead tracking damps out HTTP-latency yaw overshoot
                        float effSteer = _autonomousSteerRatio;
                        if (_autonomousHasLookahead && !BumperBlocked && !BoundaryBlocked && !IsColliding)
                        {
                            float ldx = _autonomousLookaheadX - transform.position.x;
                            float ldz = _autonomousLookaheadZ - transform.position.z;
                            if (ldx * ldx + ldz * ldz > 0.25f)
                            {
                                float tgtYaw = Mathf.Atan2(ldx, ldz) * Mathf.Rad2Deg;
                                float liveErr = Mathf.DeltaAngle(transform.eulerAngles.y, tgtYaw);
                                effSteer = Mathf.Abs(liveErr) > 1.5f ? Mathf.Clamp(liveErr / 38.0f, -0.92f, 0.92f) : 0f;
                            }
                        }
                        targetYaw = effSteer * turnRateDegPerSec * 0.85f;
                        targetSteer = effSteer * maxSteerAngleDeg;
                        break;
                    case "LEFT":
                        targetSpeed = pivotNow ? 0f : safeTurnFwd;
                        targetYaw = -turnRateDegPerSec;
                        targetSteer = -maxSteerAngleDeg;
                        break;
                    case "RIGHT":
                        targetSpeed = pivotNow ? 0f : safeTurnFwd;
                        targetYaw = turnRateDegPerSec;
                        targetSteer = maxSteerAngleDeg;
                        break;
                    case "REVERSE":
                        targetSpeed = -Mathf.Min(
                            _autonomousRecommendedSpeedMps > 0.05f ? _autonomousRecommendedSpeedMps : reverseSpeedMps,
                            reverseSpeedMps * 1.25f);
                        targetYaw = 0f;
                        targetSteer = 0f;
                        break;
                    default: // STOP
                        targetSpeed = 0f;
                        targetYaw = 0f;
                        targetSteer = 0f;
                        break;
                }
            }

            // Safety forward/rear bumper & reconstructed-terrain boundary guards
            if (enableSafetyBumper && BumperBlocked && targetSpeed > 0f)
            {
                targetSpeed = 0f;
                if (controlMode == RoverControlMode.Autonomous && ActiveCommand == "FORWARD")
                {
                    ActiveCommand = "STOP";
                    ActiveCommandReason = $"Forward bumper blocked ({fwdObsDist:F2} m to {fwdObsName}); requesting AI reverse/avoidance";
                }
                if (CurrentSpeedMps > 0.25f)
                {
                    RecordCollisionEvent("BUMPER_EMERGENCY_STOP", fwdObsName, fwdObsPt, incrementCounter: false);
                }
            }

            if (BoundaryBlocked && targetSpeed > 0f)
            {
                targetSpeed = 0f;
                if (controlMode == RoverControlMode.Autonomous && ActiveCommand == "FORWARD")
                {
                    ActiveCommand = "STOP";
                    ActiveCommandReason = "Reconstructed terrain boundary ahead; waiting for inward turn/reverse";
                }
            }

            if ((enableSafetyBumper && RearBumperBlocked && targetSpeed < 0f) || (!rearGroundOk && targetSpeed < 0f))
            {
                targetSpeed = 0f;
                if (controlMode == RoverControlMode.Autonomous && ActiveCommand == "REVERSE")
                {
                    ActiveCommand = "STOP";
                    ActiveCommandReason = !rearGroundOk
                        ? "Rear terrain boundary reached during reverse"
                        : "Rear bumper blocked (< 0.90 m) during reverse";
                }
            }

            ExecutePhysicsStep(dt, targetSpeed, targetYaw, targetSteer);
        }

        /// <summary>
        /// Advances rover kinematics with unconditional 3D swept collision prevention and
        /// post-motion penetration resolution. Callable from both Update() and deterministic tests.
        /// </summary>
        public void ExecutePhysicsStep(float dt, float targetSpeed, float targetYaw, float targetSteer = 0f)
        {
            if (dt <= 0f) return;
            EnsureSolidRoverPhysics();

            // Apply brisk braking when stopping for a rock/bumper/boundary
            float effAccel = (Mathf.Abs(targetSpeed) < 0.01f && Mathf.Abs(CurrentSpeedMps) > 0.01f)
                ? accelRate * 2.2f
                : accelRate;
            CurrentSpeedMps = Mathf.MoveTowards(CurrentSpeedMps, targetSpeed, effAccel * dt);
            CurrentYawRateDeg = Mathf.MoveTowards(CurrentYawRateDeg, targetYaw, turnRateDegPerSec * 3.5f * dt);
            _currentSteerDeg = Mathf.MoveTowards(_currentSteerDeg, targetSteer, 100.0f * dt);

            if (Mathf.Abs(CurrentYawRateDeg) > 0.01f)
            {
                transform.Rotate(Vector3.up, CurrentYawRateDeg * dt, Space.World);
                Physics.SyncTransforms();
            }

            Vector3 flatFwd = Vector3.ProjectOnPlane(transform.forward, Vector3.up).normalized;
            if (flatFwd.sqrMagnitude < 1e-4f) flatFwd = Vector3.forward;
            Vector3 displacement = flatFwd * (CurrentSpeedMps * dt);

            bool sweepBlocked = false;
            string sweepObj = "";
            Vector3 sweepPt = transform.position;

            // Unconditional 3D solid collision sweep (prevents rock penetration & tunneling at any speed)
            if (displacement.sqrMagnitude > 1e-8f)
            {
                sweepBlocked = TrySweepRoverDisplacement(displacement, out Vector3 allowedDisp, out sweepObj, out sweepPt);
                if (sweepBlocked)
                {
                    displacement = allowedDisp;
                    CurrentSpeedMps = 0f;
                }

                if (displacement.sqrMagnitude > 1e-8f)
                {
                    Vector3 candidatePos = transform.position + displacement;
                    if (!enableTerrainBoundaryGuard || reconstructedTerrainRoot == null || HasSufficientReconstructedGround(candidatePos))
                    {
                        transform.position = candidatePos;
                    }
                    else
                    {
                        CurrentSpeedMps = 0f;
                        BoundaryBlocked = true;
                    }
                }
                Physics.SyncTransforms();
            }

            // Unconditional post-move / post-rotation depenetration against static/dynamic obstacle colliders
            bool depenetrated = ResolveObstaclePenetration(out string depenObj, out Vector3 depenPt);

            // Update collision telemetry and log physical contacts separately from AI perception logs
            if (sweepBlocked)
            {
                IsColliding = true;
                CollisionStateText = $"COLLISION BLOCKED ({sweepObj})";
                RecordCollisionEvent("SWEEP_BLOCK", sweepObj, sweepPt, incrementCounter: true);
            }
            else if (depenetrated)
            {
                IsColliding = true;
                CollisionStateText = $"DEPENETRATED ({depenObj})";
                CurrentSpeedMps = 0f;
                RecordCollisionEvent("PENETRATION_RESOLVE", depenObj, depenPt, incrementCounter: true);
            }
            else if (_physxContactActive)
            {
                IsColliding = true;
                CollisionStateText = $"PHYSX CONTACT ({_physxContactName})";
            }
            else
            {
                IsColliding = false;
                CollisionStateText = BumperBlocked ? $"BUMPER GUARD ({BumperObstacleName})" : "CLEAR";
            }

            // Track local odometry
            float stepDist = Vector3.Distance(
                new Vector3(transform.position.x, 0f, transform.position.z),
                new Vector3(_lastOdomPos.x, 0f, _lastOdomPos.z));
            if (stepDist < 5.0f)
                DistanceTravelledM += stepDist;
            _lastOdomPos = transform.position;

            // Ground chassis & orient pitch/roll strictly to Reconstructed_LuSNAR_Terrain
            UpdateTerrainGrounding(dt);
            Physics.SyncTransforms();

            // Animate 6 wheels (proportional forward/reverse spin + counter-steering + real terrain suspension)
            UpdateWheels(CurrentSpeedMps * dt, CurrentYawRateDeg * dt);
        }

        private static Vector3 SafeClosestPoint(Collider col, Vector3 worldPos)
        {
            if (col == null) return worldPos;
            if (col is MeshCollider mc && !mc.convex)
                return col.bounds.ClosestPoint(worldPos);
            return col.ClosestPoint(worldPos);
        }

        private bool IsObstacleCollider(Collider col)
        {
            if (col == null || !col.enabled || col.isTrigger) return false;
            if (col.transform.IsChildOf(transform)) return false;
            if (col.gameObject.name.Equals("Simulated_Surrounding_Regolith_Skirt", StringComparison.Ordinal)) return false;
            return true;
        }

        private bool IsBlockingObstacleHit(RaycastHit hit)
        {
            if (hit.collider == null || !IsObstacleCollider(hit.collider)) return false;
            // All non-terrain colliders (Simulated_Rock_*, boulders, structures) are unconditionally solid obstacles
            // regardless of surface normal angle so smooth rounded rock domes cannot be climbed or penetrated.
            if (!IsReconstructedTerrainTransform(hit.transform))
                return true;

            // For Reconstructed_LuSNAR_Terrain itself, only sheer vertical boulder/crater faces rising
            // well above local ground height act as blocking horizontal obstacles.
            float slope = Vector3.Angle(hit.normal, Vector3.up);
            float localGroundY = transform.position.y - chassisGroundClearanceM;
            return slope > 36.0f && hit.point.y > (localGroundY + 0.24f);
        }

        /// <summary>
        /// Full-width 3D volumetric sweep starting inside the chassis so rocks right against the
        /// front/rear bumper or anywhere across the 1.50 m wheel track are never missed.
        /// </summary>
        public bool CheckObstacleVolume(
            bool forward,
            float scanDistM,
            out float clearDistM,
            out string hitName,
            out Vector3 hitPoint)
        {
            clearDistM = float.PositiveInfinity;
            hitName = "NONE";
            hitPoint = Vector3.zero;

            Vector3 dir = forward ? transform.forward : -transform.forward;
            float startLocalZ = forward ? 0.25f : -0.25f;
            float boxHalfZ = 0.10f;
            float noseOffsetM = Mathf.Max(0.05f, (roverColliderSize.z * 0.5f) - (Mathf.Abs(startLocalZ) + boxHalfZ));
            Vector3 startCenter = transform.TransformPoint(new Vector3(0f, roverColliderCenter.y + 0.02f, startLocalZ));
            Vector3 halfExt = new Vector3(roverColliderSize.x * 0.49f, roverColliderSize.y * 0.44f, boxHalfZ);

            float totalCastDist = noseOffsetM + Mathf.Max(0.1f, scanDistM);
            int count = Physics.BoxCastNonAlloc(
                startCenter, halfExt, dir, _rayHits, transform.rotation, totalCastDist,
                terrainLayerMask, QueryTriggerInteraction.Ignore);

            bool found = false;
            float bestDist = float.MaxValue;
            RaycastHit bestHit = default;
            for (int i = 0; i < count; i++)
            {
                RaycastHit h = _rayHits[i];
                if (!IsBlockingObstacleHit(h)) continue;
                if (h.distance < bestDist)
                {
                    bestDist = h.distance;
                    bestHit = h;
                    found = true;
                }
            }

            if (found)
            {
                clearDistM = Mathf.Max(0f, bestHit.distance - noseOffsetM);
                hitName = bestHit.collider.gameObject.name;
                hitPoint = bestHit.point;
                return true;
            }
            return false;
        }

        /// <summary>
        /// Sweeps the full 3D rover collision envelope along the requested displacement.
        /// Blocks movement before penetration or tunneling can occur at any speed.
        /// </summary>
        private bool TrySweepRoverDisplacement(
            Vector3 displacement,
            out Vector3 allowedDisp,
            out string hitObjName,
            out Vector3 hitPt)
        {
            allowedDisp = displacement;
            hitObjName = "";
            hitPt = transform.position;

            float stepLen = displacement.magnitude;
            if (stepLen <= 1e-6f) return false;
            Vector3 moveDir = displacement / stepLen;

            Vector3 worldCenter = transform.TransformPoint(roverColliderCenter);
            Vector3 halfExt = roverColliderSize * 0.5f;

            // 1. Check immediate overlap with non-terrain obstacles (BoxCast ignores colliders overlapping at t=0)
            int ovCount = Physics.OverlapBoxNonAlloc(
                worldCenter, halfExt, _overlapCols, transform.rotation,
                terrainLayerMask, QueryTriggerInteraction.Ignore);
            for (int i = 0; i < ovCount; i++)
            {
                Collider col = _overlapCols[i];
                if (!IsObstacleCollider(col) || IsReconstructedTerrainTransform(col.transform)) continue;

                Vector3 sepDir = Vector3.zero;
                float sepDist = 0f;
                bool hasSep = _chassisCollider != null && Physics.ComputePenetration(
                    _chassisCollider, transform.position, transform.rotation,
                    col, col.transform.position, col.transform.rotation,
                    out sepDir, out sepDist);
                Vector3 awayDir;
                if (hasSep && sepDist > 0.001f)
                {
                    awayDir = Vector3.ProjectOnPlane(sepDir, Vector3.up);
                    if (awayDir.sqrMagnitude > 1e-4f) awayDir.Normalize();
                    else awayDir = sepDir.normalized;
                }
                else
                {
                    awayDir = Vector3.ProjectOnPlane(transform.position - col.bounds.center, Vector3.up);
                    if (awayDir.sqrMagnitude > 1e-4f) awayDir.Normalize();
                    else awayDir = -moveDir;
                }

                // Allow escaping cleanly away from the rock; block pushing further into it
                if (Vector3.Dot(moveDir, awayDir) < 0.08f)
                {
                    allowedDisp = Vector3.zero;
                    hitObjName = col.gameObject.name;
                    hitPt = SafeClosestPoint(col, worldCenter);
                    return true;
                }
            }

            // 2. Continuous swept BoxCast along moveDir across full step + skin width
            float castDist = stepLen + Mathf.Max(0.02f, collisionSkinWidthM);
            int hits = Physics.BoxCastNonAlloc(
                worldCenter, halfExt, moveDir, _rayHits, transform.rotation, castDist,
                terrainLayerMask, QueryTriggerInteraction.Ignore);

            bool found = false;
            float bestDist = float.MaxValue;
            RaycastHit bestHit = default;
            for (int i = 0; i < hits; i++)
            {
                RaycastHit h = _rayHits[i];
                if (!IsBlockingObstacleHit(h)) continue;
                if (h.distance < bestDist)
                {
                    bestDist = h.distance;
                    bestHit = h;
                    found = true;
                }
            }

            if (found && bestDist < castDist)
            {
                float safeDist = Mathf.Max(0f, bestDist - Mathf.Max(0.02f, collisionSkinWidthM));
                allowedDisp = moveDir * Mathf.Min(stepLen, safeDist);
                hitObjName = bestHit.collider.gameObject.name;
                hitPt = bestHit.point;
                return true;
            }
            return false;
        }

        /// <summary>
        /// Resolves any residual overlap between the rover collider and non-terrain obstacle colliders
        /// (e.g. from turning next to a boulder) so the rover never remains embedded inside a collider.
        /// </summary>
        public bool ResolveObstaclePenetration(out string hitObjName, out Vector3 hitPt)
        {
            hitObjName = "";
            hitPt = transform.position;
            if (_chassisCollider == null) return false;

            bool resolvedAny = false;
            Vector3 halfExt = roverColliderSize * 0.5f;

            for (int iter = 0; iter < 3; iter++)
            {
                Vector3 worldCenter = transform.TransformPoint(roverColliderCenter);
                int count = Physics.OverlapBoxNonAlloc(
                    worldCenter, halfExt, _overlapCols, transform.rotation,
                    terrainLayerMask, QueryTriggerInteraction.Ignore);

                bool movedThisIter = false;
                for (int i = 0; i < count; i++)
                {
                    Collider col = _overlapCols[i];
                    if (!IsObstacleCollider(col) || IsReconstructedTerrainTransform(col.transform)) continue;

                    if (Physics.ComputePenetration(
                        _chassisCollider, transform.position, transform.rotation,
                        col, col.transform.position, col.transform.rotation,
                        out Vector3 sepDir, out float sepDist) && sepDist > 0.002f)
                    {
                        Vector3 pushDir = Vector3.ProjectOnPlane(sepDir, Vector3.up);
                        if (pushDir.sqrMagnitude > 1e-4f)
                        {
                            pushDir.Normalize();
                        }
                        else
                        {
                            pushDir = Vector3.ProjectOnPlane(transform.position - col.bounds.center, Vector3.up);
                            pushDir = pushDir.sqrMagnitude > 1e-4f ? pushDir.normalized : -transform.forward;
                        }

                        transform.position += pushDir * (sepDist + 0.015f);
                        Physics.SyncTransforms();
                        resolvedAny = true;
                        movedThisIter = true;
                        hitObjName = col.gameObject.name;
                        hitPt = SafeClosestPoint(col, worldCenter);
                    }
                    else
                    {
                        Vector3 pushDir = Vector3.ProjectOnPlane(transform.position - col.bounds.center, Vector3.up);
                        pushDir = pushDir.sqrMagnitude > 1e-4f ? pushDir.normalized : -transform.forward;
                        transform.position += pushDir * 0.06f;
                        Physics.SyncTransforms();
                        resolvedAny = true;
                        movedThisIter = true;
                        hitObjName = col.gameObject.name;
                        hitPt = SafeClosestPoint(col, worldCenter);
                    }
                }
                if (!movedThisIter) break;
            }
            return resolvedAny;
        }

        private void OnCollisionEnter(Collision collision)
        {
            if (collision == null || collision.collider == null) return;
            if (!IsObstacleCollider(collision.collider) || IsReconstructedTerrainTransform(collision.transform)) return;
            _physxContactActive = true;
            _physxContactName = collision.collider.gameObject.name;
            _physxContactPoint = collision.contactCount > 0 ? collision.GetContact(0).point : SafeClosestPoint(collision.collider, transform.position);
            IsColliding = true;
            CollisionStateText = $"PHYSX CONTACT ({_physxContactName})";
            CurrentSpeedMps = 0f;
            RecordCollisionEvent("PHYSX_COLLISION", _physxContactName, _physxContactPoint, incrementCounter: true);
        }

        private void OnCollisionStay(Collision collision)
        {
            if (collision == null || collision.collider == null) return;
            if (!IsObstacleCollider(collision.collider) || IsReconstructedTerrainTransform(collision.transform)) return;
            _physxContactActive = true;
            _physxContactName = collision.collider.gameObject.name;
            _physxContactPoint = collision.contactCount > 0 ? collision.GetContact(0).point : SafeClosestPoint(collision.collider, transform.position);
        }

        private void OnCollisionExit(Collision collision)
        {
            if (collision != null && collision.collider != null && collision.collider.gameObject.name == _physxContactName)
            {
                _physxContactActive = false;
                _physxContactName = "";
            }
        }

        private void RecordCollisionEvent(string eventType, string objectName, Vector3 contactUnity, bool incrementCounter)
        {
            string safeObj = string.IsNullOrEmpty(objectName) ? "UNKNOWN_OBSTACLE" : objectName;
            float now = Time.realtimeSinceStartup;
            string dedupKey = eventType + "|" + safeObj;
            bool shouldLog = (now - _lastCollisionLogRealtime) >= collisionLogCooldownSec || dedupKey != _lastLoggedCollisionKey;

            if (incrementCounter && shouldLog)
            {
                CollisionCount++;
            }

            LastCollisionObject = safeObj;
            LastCollisionContactUnity = contactUnity;
            LastCollisionTimeSec = Time.time;
            LastCollisionEventSummary = $"{eventType}: {safeObj} @ ({contactUnity.x:F2}, {contactUnity.y:F2}, {contactUnity.z:F2})";

            if (shouldLog)
            {
                _lastCollisionLogRealtime = now;
                _lastLoggedCollisionKey = dedupKey;
                LogCollisionEventToDisk(eventType, safeObj, contactUnity);
            }
        }

        private void LogCollisionEventToDisk(string eventType, string objectName, Vector3 contactUnity)
        {
            if (string.IsNullOrEmpty(collisionLogPath)) return;
            try
            {
                string dir = Path.GetDirectoryName(collisionLogPath);
                if (!string.IsNullOrEmpty(dir) && !Directory.Exists(dir))
                    Directory.CreateDirectory(dir);

                Vector3 roverNative = CoordinateUtils.UnityToRoverPoint(transform.position);
                Vector3 contactNative = CoordinateUtils.UnityToRoverPoint(contactUnity);
                string escObj = objectName.Replace("\\", "\\\\").Replace("\"", "\\\"");
                string escCmd = (ActiveCommand ?? "STOP").Replace("\"", "\\\"");
                CultureInfo inv = CultureInfo.InvariantCulture;

                string line = string.Format(
                    inv,
                    "{{\"timestamp\":\"{0}\",\"event_type\":\"{1}\",\"object_name\":\"{2}\"," +
                    "\"rover_unity_xyz\":[{3:F3},{4:F3},{5:F3}],\"rover_native_xyz\":[{6:F3},{7:F3},{8:F3}]," +
                    "\"contact_unity_xyz\":[{9:F3},{10:F3},{11:F3}],\"contact_native_xyz\":[{12:F3},{13:F3},{14:F3}]," +
                    "\"coordinate_frame\":\"unity_world_and_rover_native\",\"rover_speed_mps\":{15:F3}," +
                    "\"control_mode\":\"{16}\",\"active_command\":\"{17}\",\"collision_count\":{18}}}",
                    DateTime.UtcNow.ToString("yyyy-MM-ddTHH:mm:ss.fffZ", inv),
                    eventType,
                    escObj,
                    transform.position.x, transform.position.y, transform.position.z,
                    roverNative.x, roverNative.y, roverNative.z,
                    contactUnity.x, contactUnity.y, contactUnity.z,
                    contactNative.x, contactNative.y, contactNative.z,
                    CurrentSpeedMps,
                    controlMode.ToString(),
                    escCmd,
                    CollisionCount);

                File.AppendAllText(collisionLogPath, line + Environment.NewLine);
            }
            catch (Exception)
            {
                // Logging must never interrupt physics simulation
            }
        }

        private void ReadManualInputs(out float speed, out float yaw, out float steer)
        {
            float v = 0f;
            float h = 0f;
            bool brake = false;

#if ENABLE_INPUT_SYSTEM
            var kb = Keyboard.current;
            if (kb != null)
            {
                if (kb.wKey.isPressed || kb.upArrowKey.isPressed) v += 1f;
                if (kb.sKey.isPressed || kb.downArrowKey.isPressed) v -= 1f;
                if (kb.dKey.isPressed || kb.rightArrowKey.isPressed) h += 1f;
                if (kb.aKey.isPressed || kb.leftArrowKey.isPressed) h -= 1f;
                brake = kb.spaceKey.isPressed;
            }
#else
            v = Input.GetAxisRaw("Vertical");
            h = Input.GetAxisRaw("Horizontal");
            brake = Input.GetKey(KeyCode.Space);
#endif
            if (brake)
            {
                speed = 0f;
                yaw = 0f;
                steer = 0f;
                ActiveCommand = "STOP";
                ActiveCommandReason = "Manual brake (Space)";
                return;
            }

            speed = v >= 0f ? v * forwardSpeedMps : v * reverseSpeedMps;
            yaw = h * turnRateDegPerSec;
            steer = h * maxSteerAngleDeg;

            if (Mathf.Abs(h) > 0.1f && Mathf.Abs(v) < 0.1f)
            {
                speed = BoundaryBlocked ? 0f : turnSpeedMps * 0.5f;
            }

            if (Mathf.Abs(h) > 0.1f)
                ActiveCommand = h < 0f ? "LEFT" : "RIGHT";
            else if (v > 0.1f)
                ActiveCommand = "FORWARD";
            else if (v < -0.1f)
                ActiveCommand = "REVERSE";
            else
                ActiveCommand = "STOP";

            ActiveCommandReason = "Manual keyboard control (WASD / Arrows)";
        }

        private void SnapToTerrainImmediate()
        {
            UpdateTerrainGrounding(1.0f, immediate: true);
        }

        private void UpdateTerrainGrounding(float dt, bool immediate = false)
        {
            Vector3[] localSamples =
            {
                new Vector3(-0.62f, 0f,  0.75f),
                new Vector3( 0.62f, 0f,  0.75f),
                new Vector3(-0.62f, 0f, -0.75f),
                new Vector3( 0.62f, 0f, -0.75f),
                Vector3.zero
            };

            float ySum = 0f;
            Vector3 nSum = Vector3.zero;
            int hits = 0;
            string centerChunk = CurrentTerrainChunk;

            for (int s = 0; s < localSamples.Length; s++)
            {
                Vector3 worldPt = transform.TransformPoint(localSamples[s]);
                Vector3 rayStart = new Vector3(worldPt.x, transform.position.y + raycastStartHeightM, worldPt.z);
                if (RaycastReconstructedTerrain(rayStart, Vector3.down, raycastMaxDistM, out RaycastHit hit))
                {
                    ySum += hit.point.y;
                    nSum += hit.normal;
                    hits++;
                    if (s == localSamples.Length - 1 || hits == 1)
                        centerChunk = hit.collider.gameObject.name;
                }
            }

            IsGrounded = hits > 0;
            GroundedOnReconstructedTerrain = hits > 0;
            if (!IsGrounded) return;

            CurrentTerrainChunk = centerChunk;

            float targetY = (ySum / hits) + chassisGroundClearanceM;
            Vector3 avgNormal = (nSum / hits).normalized;
            CurrentTerrainSlopeDeg = Vector3.Angle(avgNormal, Vector3.up);
            if (CurrentTerrainSlopeDeg > maxTiltDeg)
            {
                avgNormal = Vector3.RotateTowards(Vector3.up, avgNormal, maxTiltDeg * Mathf.Deg2Rad, 0f);
            }

            Vector3 pos = transform.position;
            pos.y = immediate ? targetY : Mathf.Lerp(pos.y, targetY, 1f - Mathf.Exp(-groundFollowSmooth * dt));
            transform.position = pos;

            Vector3 fwdProjected = Vector3.ProjectOnPlane(transform.forward, avgNormal).normalized;
            if (fwdProjected.sqrMagnitude > 1e-4f)
            {
                Quaternion targetRot = Quaternion.LookRotation(fwdProjected, avgNormal);
                transform.rotation = immediate
                    ? targetRot
                    : Quaternion.Slerp(transform.rotation, targetRot, 1f - Mathf.Exp(-groundFollowSmooth * dt));
            }
        }

        private void UpdateWheels(float forwardDistM, float yawDeltaDeg)
        {
            CacheWheelRestPositions();
            float spinDeltaDeg = (forwardDistM / Mathf.Max(wheelRadiusM, 0.05f)) * Mathf.Rad2Deg;
            _wheelSpinDeg = (_wheelSpinDeg + spinDeltaDeg) % 360f;

            for (int i = 0; i < 6; i++)
            {
                Transform pivot = i < wheelSteerPivots.Length ? wheelSteerPivots[i] : null;
                Transform mesh = i < wheelMeshes.Length ? wheelMeshes[i] : null;

                if (pivot != null)
                {
                    float steerSign = (i == 0 || i == 3) ? 1f : ((i == 2 || i == 5) ? -0.65f : 0f);
                    pivot.localRotation = Quaternion.Euler(0f, _currentSteerDeg * steerSign, 0f);

                    Vector3 restWorld = transform.TransformPoint(_wheelRestLocalPos[i]);
                    Vector3 rayOrigin = restWorld + transform.up * 0.65f;
                    float suspOffset = 0f;
                    if (RaycastReconstructedTerrain(rayOrigin, -transform.up, 1.6f, out RaycastHit hit))
                    {
                        float desiredLocalY = transform.InverseTransformPoint(hit.point).y + wheelRadiusM;
                        suspOffset = Mathf.Clamp(desiredLocalY - _wheelRestLocalPos[i].y, -0.14f, 0.14f);
                    }
                    Vector3 lp = _wheelRestLocalPos[i];
                    lp.y += suspOffset;
                    pivot.localPosition = Vector3.Lerp(pivot.localPosition, lp, 0.35f);
                }

                if (mesh != null)
                {
                    bool isLeft = i < 3;
                    float diffSpin = (isLeft ? 1f : -1f) * yawDeltaDeg * 0.6f;
                    mesh.Rotate(Vector3.right, spinDeltaDeg + diffSpin, Space.Self);
                }
            }
        }

        public Vector3 GetRoverNativePosition()
        {
            return CoordinateUtils.UnityToRoverPoint(transform.position);
        }
    }
}
