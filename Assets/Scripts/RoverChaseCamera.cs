using UnityEngine;
#if ENABLE_INPUT_SYSTEM
using UnityEngine.InputSystem;
#endif

namespace LunarRoverSim
{
    /// <summary>
    /// Smooth 3rd-person chase / inspection camera following the Lunar Rover
    /// in Unity world coordinates. Press [C] to cycle viewing angles.
    /// </summary>
    public class RoverChaseCamera : MonoBehaviour
    {
        public Transform target;
        public float followSmooth = 5.0f;
        public float lookSmooth = 8.0f;

        private readonly Vector3[] _offsets =
        {
            new Vector3(0.0f, 3.4f, -5.8f),    // 0: Classic 3rd-person rover chase
            new Vector3(4.2f, 2.8f, -3.5f),    // 1: Right-quarter inspection view
            new Vector3(0.0f, 11.5f, -9.0f),   // 2: High tactical terrain overview
        };
        private int _presetIndex;

        private void LateUpdate()
        {
            if (target == null) return;

            bool cyclePressed = false;
#if ENABLE_INPUT_SYSTEM
            if (Keyboard.current != null && Keyboard.current.cKey.wasPressedThisFrame)
                cyclePressed = true;
#else
            if (Input.GetKeyDown(KeyCode.C))
                cyclePressed = true;
#endif
            if (cyclePressed)
                _presetIndex = (_presetIndex + 1) % _offsets.Length;

            Vector3 desiredPos = target.TransformPoint(_offsets[_presetIndex]);
            transform.position = Vector3.Lerp(transform.position, desiredPos, 1f - Mathf.Exp(-followSmooth * Time.deltaTime));

            Vector3 lookTarget = target.position + target.forward * 2.5f + Vector3.up * 0.6f;
            Quaternion desiredRot = Quaternion.LookRotation((lookTarget - transform.position).normalized, Vector3.up);
            transform.rotation = Quaternion.Slerp(transform.rotation, desiredRot, 1f - Mathf.Exp(-lookSmooth * Time.deltaTime));
        }
    }
}
