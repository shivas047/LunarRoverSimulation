using UnityEngine;

namespace LunarRoverSim
{
    /// <summary>
    /// Verified coordinate conversions between LuSNAR Rover Native Frame
    /// (+X Forward, +Y Right, +Z Down, Right-Handed, Origin = Rover Centre)
    /// and Unity World Frame (+X Right, +Y Up, +Z Forward, Left-Handed).
    ///
    /// Mapping:
    ///     x_Unity =  y_Rover
    ///     y_Unity = -z_Rover
    ///     z_Unity =  x_Rover
    /// </summary>
    public static class CoordinateUtils
    {
        /// <summary>
        /// Validated left navigation camera position in Rover Native Frame (metres):
        /// [1.0, -0.155, -1.5] -> Unity local [-0.155, +1.5, +1.0].
        /// </summary>
        public static readonly Vector3 CameraOriginRover = new Vector3(1.0f, -0.155f, -1.5f);
        public static readonly Vector3 CameraLocalPositionUnity = RoverToUnityPoint(CameraOriginRover);

        /// <summary>
        /// Documented camera pitch is -20 deg about Rover +Y (20 deg downward).
        /// In Unity's left-handed frame, tilting +Z forward downward toward -Y is +20 deg about Unity +X.
        /// </summary>
        public static readonly Vector3 CameraLocalEulerUnity = new Vector3(20.0f, 0.0f, 0.0f);

        /// <summary>LuSNAR left navigation camera vertical/horizontal FOV (80 deg x 80 deg, 1024x1024).</summary>
        public const float CameraFovDeg = 80.0f;

        /// <summary>Convert a 3D point from LuSNAR Rover Native Frame to Unity coordinates.</summary>
        public static Vector3 RoverToUnityPoint(Vector3 rover)
        {
            return new Vector3(rover.y, -rover.z, rover.x);
        }

        /// <summary>Convert a 3D point from Unity coordinates back to LuSNAR Rover Native Frame.</summary>
        public static Vector3 UnityToRoverPoint(Vector3 unity)
        {
            return new Vector3(unity.z, unity.x, -unity.y);
        }

        /// <summary>Convert a unit direction vector from Rover Native Frame to Unity coordinates.</summary>
        public static Vector3 RoverToUnityDirection(Vector3 roverDir)
        {
            return new Vector3(roverDir.y, -roverDir.z, roverDir.x).normalized;
        }

        /// <summary>Run built-in self-tests verifying basis vectors, camera mount, and round-trip exactness.</summary>
        public static bool RunSelfTests(out string summary)
        {
            Vector3 fwd = RoverToUnityPoint(new Vector3(1f, 0f, 0f));
            Vector3 right = RoverToUnityPoint(new Vector3(0f, 1f, 0f));
            Vector3 down = RoverToUnityPoint(new Vector3(0f, 0f, 1f));
            Vector3 camU = RoverToUnityPoint(CameraOriginRover);
            Vector3 rt = UnityToRoverPoint(camU);

            bool ok =
                Vector3.Distance(fwd, Vector3.forward) < 1e-6f &&
                Vector3.Distance(right, Vector3.right) < 1e-6f &&
                Vector3.Distance(down, Vector3.down) < 1e-6f &&
                Vector3.Distance(camU, new Vector3(-0.155f, 1.5f, 1.0f)) < 1e-6f &&
                Vector3.Distance(rt, CameraOriginRover) < 1e-6f;

            summary = ok
                ? $"CoordinateUtils PASSED: Rover(+X,+Y,+Z)->Unity(+Z,+X,-Y), CamUnity={camU}"
                : $"CoordinateUtils FAILED: fwd={fwd}, right={right}, down={down}, camU={camU}";
            return ok;
        }
    }
}
