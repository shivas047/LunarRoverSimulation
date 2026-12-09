using UnityEngine;

namespace LunarRoverSim
{
    /// <summary>
    /// Captures RGB frames from the rover's calibrated forward navigation camera
    /// (local position [-0.155, 1.5, 1.0], pitch +20 deg downward, 80 deg FOV)
    /// into a reusable RenderTexture and PNG byte buffer for the Python AI bridge
    /// and live dashboard view without allocating per-frame GC garbage.
    /// </summary>
    public class RoverCameraCapture : MonoBehaviour
    {
        [Header("Camera & Capture Settings")]
        public Camera roverCamera;
        public int captureWidth = 320;
        public int captureHeight = 320;

        public RenderTexture LiveRenderTexture { get; private set; }
        public int FrameCounter { get; private set; }

        private Texture2D _readbackTex;

        private void Awake()
        {
            EnsureCameraAndTextures();
        }

        public void EnsureCameraAndTextures()
        {
            if (roverCamera == null)
                roverCamera = GetComponentInChildren<Camera>();

            if (LiveRenderTexture == null || LiveRenderTexture.width != captureWidth || LiveRenderTexture.height != captureHeight)
            {
                if (LiveRenderTexture != null) LiveRenderTexture.Release();
                LiveRenderTexture = new RenderTexture(captureWidth, captureHeight, 24, RenderTextureFormat.ARGB32)
                {
                    name = "RoverFrontCam_RT",
                    filterMode = FilterMode.Bilinear
                };
                LiveRenderTexture.Create();
            }

            if (roverCamera != null)
            {
                roverCamera.targetTexture = LiveRenderTexture;
                roverCamera.fieldOfView = CoordinateUtils.CameraFovDeg;
                roverCamera.clearFlags = CameraClearFlags.SolidColor;
                roverCamera.backgroundColor = new Color(0.008f, 0.010f, 0.018f, 1.0f);
                roverCamera.nearClipPlane = 0.25f;
                roverCamera.farClipPlane = 250.0f;
            }

            if (_readbackTex == null || _readbackTex.width != captureWidth || _readbackTex.height != captureHeight)
            {
                _readbackTex = new Texture2D(captureWidth, captureHeight, TextureFormat.RGB24, false);
            }
        }

        /// <summary>
        /// Renders the rover navigation camera on demand and returns PNG-encoded RGB bytes.
        /// Called only at the throttled AI update rate (e.g. 5 Hz) to keep Unity FPS high.
        /// </summary>
        public byte[] CapturePngFrame(out int frameId)
        {
            EnsureCameraAndTextures();
            FrameCounter++;
            frameId = FrameCounter;

            if (roverCamera == null)
                return null;

            roverCamera.Render();

            RenderTexture prev = RenderTexture.active;
            RenderTexture.active = LiveRenderTexture;
            _readbackTex.ReadPixels(new Rect(0, 0, captureWidth, captureHeight), 0, 0, false);
            _readbackTex.Apply(false, false);
            RenderTexture.active = prev;

            return _readbackTex.EncodeToPNG();
        }

        private void OnDestroy()
        {
            if (LiveRenderTexture != null)
            {
                if (roverCamera != null && roverCamera.targetTexture == LiveRenderTexture)
                    roverCamera.targetTexture = null;
                LiveRenderTexture.Release();
                Destroy(LiveRenderTexture);
            }
            if (_readbackTex != null)
                Destroy(_readbackTex);
        }
    }
}
