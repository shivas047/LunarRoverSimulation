#if UNITY_EDITOR
using NUnit.Framework;
using UnityEngine;

namespace LunarRoverSim.Editor
{
    /// <summary>
    /// Unity Test Framework EditMode tests verifying Rover <-> Unity coordinate
    /// conventions, camera extrinsics, 5 autonomous commands + pivot-in-place,
    /// safe STOP fallback, and manual mode isolation from AI commands.
    /// </summary>
    public class LunarRoverEditorTests
    {
        [Test]
        public void CoordinateMapping_BasisVectorsAndCamera_AreExact()
        {
            Assert.IsTrue(CoordinateUtils.RunSelfTests(out string msg), msg);
            Assert.AreEqual(new Vector3(-0.155f, 1.5f, 1.0f), CoordinateUtils.CameraLocalPositionUnity);
            Assert.AreEqual(new Vector3(20.0f, 0.0f, 0.0f), CoordinateUtils.CameraLocalEulerUnity);
            Assert.AreEqual(80.0f, CoordinateUtils.CameraFovDeg);
        }

        [Test]
        public void RoverController_SupportsAllFiveCommandsPivotAndSafeFallback()
        {
            var go = new GameObject("TestRover");
            try
            {
                var ctrl = go.AddComponent<LunarRoverController>();
                ctrl.SetMode(RoverControlMode.Autonomous);

                foreach (string cmd in new[] { "FORWARD", "LEFT", "RIGHT", "REVERSE", "STOP" })
                {
                    ctrl.SetAutonomousCommand(cmd, $"Test {cmd}", pivotInPlace: cmd == "LEFT");
                    Assert.AreEqual(cmd, ctrl.ActiveCommand);
                    Assert.AreEqual(cmd == "LEFT", ctrl.PivotInPlaceRequested);
                }

                ctrl.SetAutonomousCommand("INVALID_CMD", "Corrupted payload test");
                Assert.AreEqual("STOP", ctrl.ActiveCommand);
            }
            finally
            {
                Object.DestroyImmediate(go);
            }
        }

        [Test]
        public void RoverController_ManualMode_IsNotOverriddenByAICommands()
        {
            var go = new GameObject("TestRoverManual");
            try
            {
                var ctrl = go.AddComponent<LunarRoverController>();
                ctrl.SetMode(RoverControlMode.Manual);
                string before = ctrl.ActiveCommand;
                ctrl.SetAutonomousCommand("REVERSE", "AI command while in manual mode", pivotInPlace: true);
                Assert.AreEqual(before, ctrl.ActiveCommand);
                Assert.IsFalse(ctrl.PivotInPlaceRequested);
            }
            finally
            {
                Object.DestroyImmediate(go);
            }
        }

        [Test]
        public void RoverPhysics_SolidCollision_BlocksMaxSpeedPassageThroughRock_EvenWithoutDetection()
        {
            var roverGo = new GameObject("TestRoverCollision");
            var rockGo = GameObject.CreatePrimitive(PrimitiveType.Sphere);
            rockGo.name = "Simulated_Rock_TestFront";
            try
            {
                // Convert rock to exact non-convex MeshCollider (matching scene static rocks)
                Object.DestroyImmediate(rockGo.GetComponent<SphereCollider>());
                var rockMc = rockGo.AddComponent<MeshCollider>();
                rockMc.sharedMesh = rockGo.GetComponent<MeshFilter>().sharedMesh;
                rockMc.convex = false;
                rockMc.isTrigger = false;
                rockMc.enabled = true;
                rockGo.transform.position = new Vector3(0f, 0.35f, 3.0f);
                rockGo.transform.localScale = new Vector3(1.2f, 0.85f, 1.1f);

                roverGo.transform.position = new Vector3(0f, 0.44f, 0.0f);
                roverGo.transform.rotation = Quaternion.identity;
                var ctrl = roverGo.AddComponent<LunarRoverController>();
                ctrl.enableSafetyBumper = false;          // Intentionally disable proactive bumper
                ctrl.enableTerrainBoundaryGuard = false;  // Isolate pure rock collision physics
                ctrl.collisionLogPath = "";
                ctrl.EnsureSolidRoverPhysics();
                Physics.SyncTransforms();

                bool everCollided = false;
                for (int step = 0; step < 60; step++)
                {
                    ctrl.ExecutePhysicsStep(0.05f, ctrl.maxSafeForwardSpeedMps, 0f, 0f);
                    if (ctrl.IsColliding) everCollided = true;
                }

                Assert.IsTrue(everCollided, "Rover must register solid physical collision against static rock MeshCollider.");
                Assert.GreaterOrEqual(ctrl.CollisionCount, 1, "CollisionCount must increment on rock impact.");
                Assert.Less(roverGo.transform.position.z, 2.0f,
                    $"Rover must NOT pass through rock at z=3.0m (final z={roverGo.transform.position.z:F2}m).");
                Assert.LessOrEqual(Mathf.Abs(ctrl.CurrentSpeedMps), 0.01f, "Rover speed must be halted on solid impact.");
            }
            finally
            {
                Object.DestroyImmediate(roverGo);
                Object.DestroyImmediate(rockGo);
                Physics.SyncTransforms();
            }
        }

        [Test]
        public void RoverPhysics_VolumetricBumper_DetectsOuterWheelTrackRock()
        {
            var roverGo = new GameObject("TestRoverBumper");
            var rockGo = GameObject.CreatePrimitive(PrimitiveType.Sphere);
            rockGo.name = "Simulated_Rock_TestOuterWheel";
            try
            {
                Object.DestroyImmediate(rockGo.GetComponent<SphereCollider>());
                var rockMc = rockGo.AddComponent<MeshCollider>();
                rockMc.sharedMesh = rockGo.GetComponent<MeshFilter>().sharedMesh;
                rockMc.convex = false;
                rockMc.enabled = true;
                // Offset laterally to x=+0.62m (outer right wheel track where old 3-ray bumper missed)
                rockGo.transform.position = new Vector3(0.62f, 0.30f, 2.60f);
                rockGo.transform.localScale = new Vector3(0.85f, 0.65f, 0.85f);

                roverGo.transform.position = new Vector3(0f, 0.44f, 0.0f);
                roverGo.transform.rotation = Quaternion.identity;
                var ctrl = roverGo.AddComponent<LunarRoverController>();
                ctrl.EnsureSolidRoverPhysics();
                Physics.SyncTransforms();

                bool hit = ctrl.CheckObstacleVolume(true, 4.0f, out float clearDist, out string hitName, out _);
                Assert.IsTrue(hit, "3D volumetric scan must detect rock aligned with outer wheel track.");
                Assert.AreEqual("Simulated_Rock_TestOuterWheel", hitName);
                Assert.Less(clearDist, 1.8f, $"Expected close clearance < 1.8m, got {clearDist:F2}m.");
            }
            finally
            {
                Object.DestroyImmediate(roverGo);
                Object.DestroyImmediate(rockGo);
                Physics.SyncTransforms();
            }
        }

        [Test]
        public void StaticRocks_EnsureStaticRockMeshColliders_ReplacesSphereWithNonConvexMesh()
        {
            var rockGo = GameObject.CreatePrimitive(PrimitiveType.Sphere);
            rockGo.name = "Simulated_Rock_LegacySphereTest";
            try
            {
                Assert.IsNotNull(rockGo.GetComponent<SphereCollider>());
                int upgraded = LunarRoverController.EnsureStaticRockMeshColliders();
                Assert.GreaterOrEqual(upgraded, 1);
                Assert.IsNull(rockGo.GetComponent<SphereCollider>(), "Legacy SphereCollider must be removed.");
                var mc = rockGo.GetComponent<MeshCollider>();
                Assert.IsNotNull(mc, "Non-convex MeshCollider must be attached.");
                Assert.IsFalse(mc.convex, "Static rock MeshCollider must be non-convex.");
                Assert.IsFalse(mc.isTrigger, "Rock collider must not be a trigger.");
                Assert.IsTrue(mc.enabled, "Rock collider must be enabled.");
                Assert.AreEqual(rockGo.GetComponent<MeshFilter>().sharedMesh, mc.sharedMesh);
            }
            finally
            {
                Object.DestroyImmediate(rockGo);
            }
        }
    }
}
#endif
