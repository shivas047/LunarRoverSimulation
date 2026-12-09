using UnityEngine;
using UnityEngine.UI;

namespace LunarRoverSim
{
    /// <summary>
    /// Full Lunar Surface Autonomous Exploration & Coverage Mission Dashboard (uGUI Canvas):
    ///   - Top Header: Mission controls (START / PAUSE / RESTART / EXPORT / MODE: AUTO|MANUAL)
    ///   - Top-Left: Live Top-Down Exploration Map showing actual reconstructed LuSNAR terrain
    ///     boundaries, planned serpentine route, completed trajectory, explored/unexplored/blocked
    ///     cells, detected hazards, active waypoint, and rover pose/heading
    ///   - Bottom-Left: Mission status, 14-state navigation telemetry, active waypoint & region,
    ///     dual coverage percentages (Accessible & Honest Total Terrain), cell counts & areas,
    ///     distance travelled, hazards detected/avoided, latest hazard notification with estimated
    ///     Unity World coordinates (non-GPS), L/C/R path safety, and rover grounding/chunk status
    ///   - Right Strip: Live Front Camera, Monocular Depth Map, and Obstacle/Pothole/Slope Overlay
    /// </summary>
    public class LunarDashboardUI : MonoBehaviour
    {
        public LunarRoverController rover;
        public RoverCameraCapture camCapture;
        public RoverAIClient aiClient;

        private RawImage _imgCamera;
        private RawImage _imgDepth;
        private RawImage _imgObstacle;
        private RawImage _imgExplorationMap;
        private Text _txtMapFooter;
        private Text _txtCommand;
        private Image _cmdBadgeBg;
        private Text _txtTelemetry;
        private Text _txtHazardBanner;
        private Text _txtReason;
        private Text _txtModeBtn;
        private Font _uiFont;

        private float _fpsSmooth = 60f;
        private bool _built;

        private void Start()
        {
            if (rover == null) rover = FindFirstObjectByType<LunarRoverController>();
            if (camCapture == null) camCapture = FindFirstObjectByType<RoverCameraCapture>();
            if (aiClient == null) aiClient = FindFirstObjectByType<RoverAIClient>();
            BuildDashboardUI();
        }

        private void BuildDashboardUI()
        {
            if (_built) return;
            _built = true;

            _uiFont = Resources.GetBuiltinResource<Font>("LegacyRuntime.ttf");
            if (_uiFont == null) _uiFont = Font.CreateDynamicFontFromOSFont("Consolas", 14);

            var canvas = GetComponent<Canvas>();
            if (canvas == null) canvas = gameObject.AddComponent<Canvas>();
            canvas.renderMode = RenderMode.ScreenSpaceOverlay;
            canvas.sortingOrder = 10;

            var scaler = GetComponent<CanvasScaler>();
            if (scaler == null) scaler = gameObject.AddComponent<CanvasScaler>();
            scaler.uiScaleMode = CanvasScaler.ScaleMode.ScaleWithScreenSize;
            scaler.referenceResolution = new Vector2(1920, 1080);
            scaler.matchWidthOrHeight = 0.5f;

            if (GetComponent<GraphicRaycaster>() == null)
                gameObject.AddComponent<GraphicRaycaster>();

            // Top Header Bar
            RectTransform header = CreatePanel("HeaderBar", transform, new Vector2(0, 1), new Vector2(1, 1), new Vector2(0.5f, 1), new Vector2(0, 0), new Vector2(0, 54), new Color(0.05f, 0.08f, 0.12f, 0.92f));
            CreateText("Title", header, "LUNAR ROVER AUTONOMOUS SURFACE EXPLORATION  |  Reconstructed LuSNAR Terrain Coverage", 18, FontStyle.Bold, new Color(0.90f, 0.95f, 1f), TextAnchor.MiddleLeft, new Vector2(18, 0), new Vector2(-560, 0));

            // Header Buttons: START, PAUSE, RESTART, EXPORT, MODE
            CreateButton("BtnStart", header, "START", new Vector2(-468, 0), new Vector2(78, 34), new Color(0.14f, 0.55f, 0.28f), () => rover?.StartSimulation());
            CreateButton("BtnPause", header, "PAUSE", new Vector2(-382, 0), new Vector2(78, 34), new Color(0.68f, 0.48f, 0.10f), () => rover?.PauseSimulation());
            CreateButton("BtnRestart", header, "RESTART", new Vector2(-286, 0), new Vector2(88, 34), new Color(0.60f, 0.20f, 0.22f), () =>
            {
                rover?.ResetRover();
                aiClient?.RequestServerReset();
            });
            CreateButton("BtnExport", header, "EXPORT", new Vector2(-194, 0), new Vector2(84, 34), new Color(0.24f, 0.42f, 0.54f), () => aiClient?.RequestMissionExport());
            _txtModeBtn = CreateButton("BtnMode", header, "MODE: AUTO", new Vector2(-18, 0), new Vector2(166, 34), new Color(0.16f, 0.38f, 0.68f), () => rover?.ToggleMode());

            // Top-Left Top-Down Exploration Map Panel (344 x 380)
            RectTransform mapPanel = CreatePanel("ExplorationMapPanel", transform, new Vector2(0, 1), new Vector2(0, 1), new Vector2(0, 1), new Vector2(14, -64), new Vector2(344, 384), new Color(0.05f, 0.07f, 0.11f, 0.90f));
            CreateText("MapHeader", mapPanel, "TOP-DOWN EXPLORATION MAP (LuSNAR Bounds)", 12, FontStyle.Bold, new Color(0.76f, 0.90f, 1f), TextAnchor.UpperLeft, new Vector2(10, 0), new Vector2(-10, -8));
            var mapGo = new GameObject("MapImage", typeof(RectTransform), typeof(RawImage));
            mapGo.transform.SetParent(mapPanel, false);
            var mapRt = mapGo.GetComponent<RectTransform>();
            mapRt.anchorMin = new Vector2(0.5f, 1f);
            mapRt.anchorMax = new Vector2(0.5f, 1f);
            mapRt.pivot = new Vector2(0.5f, 1f);
            mapRt.anchoredPosition = new Vector2(0f, -28f);
            mapRt.sizeDelta = new Vector2(320f, 320f);
            _imgExplorationMap = mapGo.GetComponent<RawImage>();
            _txtMapFooter = CreateText("MapFooter", mapPanel, "Coverage: 0.0% Accessible | 0.0% Total Terrain", 12, FontStyle.Bold, new Color(0.68f, 0.96f, 0.78f), TextAnchor.LowerCenter, new Vector2(8, 8), new Vector2(-8, -352));

            // Right Vision Strip (Camera, Monocular Depth, Obstacle/Pothole Overlay)
            RectTransform visionPanel = CreatePanel("VisionPanel", transform, new Vector2(1, 0), new Vector2(1, 1), new Vector2(1, 0.5f), new Vector2(-12, -27), new Vector2(304, -74), new Color(0.05f, 0.07f, 0.10f, 0.88f));
            _imgCamera = CreateFeedCard("CamCard", visionPanel, "1. ROVER FRONT CAMERA (80 deg FOV)", -10);
            _imgDepth = CreateFeedCard("DepthCard", visionPanel, "2. MONOCULAR DEPTH MAP", -332);
            _imgObstacle = CreateFeedCard("ObstacleCard", visionPanel, "3. OBSTACLE / POTHOLE / SLOPE MAP", -654);

            // Bottom-Left Mission & Exploration Telemetry Panel (704 x 586)
            RectTransform telPanel = CreatePanel("TelemetryPanel", transform, new Vector2(0, 0), new Vector2(0, 0), new Vector2(0, 0), new Vector2(14, 14), new Vector2(704, 586), new Color(0.05f, 0.07f, 0.11f, 0.91f));

            // Command + 14-State Badge
            RectTransform badge = CreatePanel("CommandBadge", telPanel, new Vector2(0, 1), new Vector2(1, 1), new Vector2(0.5f, 1), new Vector2(0, -10), new Vector2(-20, 42), new Color(0.14f, 0.45f, 0.22f, 0.95f));
            _cmdBadgeBg = badge.GetComponent<Image>();
            _txtCommand = CreateText("CmdText", badge, "CMD: STOP  |  STATE: NAVIGATE_TO_WAYPOINT", 18, FontStyle.Bold, Color.white, TextAnchor.MiddleCenter, Vector2.zero, Vector2.zero);

            // Telemetry Body
            _txtTelemetry = CreateText("TelemetryText", telPanel, "Initializing mission telemetry...", 13, FontStyle.Normal, new Color(0.89f, 0.93f, 0.99f), TextAnchor.UpperLeft, new Vector2(14, 96), new Vector2(-14, -58));

            // Latest Hazard Notification Bar
            RectTransform hzBar = CreatePanel("HazardBar", telPanel, new Vector2(0, 0), new Vector2(1, 0), new Vector2(0.5f, 0), new Vector2(0, 50), new Vector2(-20, 40), new Color(0.18f, 0.11f, 0.08f, 0.95f));
            _txtHazardBanner = CreateText("HazardText", hzBar, "Latest Hazard: None detected", 12, FontStyle.Bold, new Color(1.0f, 0.84f, 0.52f), TextAnchor.MiddleLeft, new Vector2(10, 2), new Vector2(-10, -2));

            // Bottom Decision Reason Line
            var reasonGo = new GameObject("ReasonText", typeof(RectTransform), typeof(Text));
            reasonGo.transform.SetParent(telPanel, false);
            var rRt = reasonGo.GetComponent<RectTransform>();
            rRt.anchorMin = new Vector2(0f, 0f);
            rRt.anchorMax = new Vector2(1f, 0f);
            rRt.pivot = new Vector2(0.5f, 0f);
            rRt.anchoredPosition = new Vector2(0f, 6f);
            rRt.sizeDelta = new Vector2(-28f, 40f);
            _txtReason = reasonGo.GetComponent<Text>();
            _txtReason.font = _uiFont;
            _txtReason.text = "Reason: Waiting for Python AI...";
            _txtReason.fontSize = 12;
            _txtReason.fontStyle = FontStyle.Italic;
            _txtReason.color = new Color(0.72f, 0.86f, 0.99f);
            _txtReason.alignment = TextAnchor.LowerLeft;
            _txtReason.horizontalOverflow = HorizontalWrapMode.Wrap;
            _txtReason.verticalOverflow = VerticalWrapMode.Truncate;
        }

        private static string FormatObstacleType(string raw)
        {
            return raw switch
            {
                "small_rock" => "Small Rock",
                "large_rock_or_boulder" => "Large Rock / Boulder",
                "pothole_or_crater" => "Pothole / Depression",
                "steep_terrain" => "Steep Slope",
                "uneven_terrain" => "Uneven Terrain",
                _ => "None",
            };
        }

        private void Update()
        {
            if (!_built || rover == null) return;
            _fpsSmooth = Mathf.Lerp(_fpsSmooth, 1.0f / Mathf.Max(Time.unscaledDeltaTime, 1e-4f), 0.1f);

            if (camCapture != null && camCapture.LiveRenderTexture != null)
                _imgCamera.texture = camCapture.LiveRenderTexture;
            if (aiClient != null)
            {
                if (aiClient.DepthMapTexture != null) _imgDepth.texture = aiClient.DepthMapTexture;
                if (aiClient.ObstacleOverlayTexture != null) _imgObstacle.texture = aiClient.ObstacleOverlayTexture;
                if (aiClient.ExplorationMapTexture != null) _imgExplorationMap.texture = aiClient.ExplorationMapTexture;
            }

            string cmd = rover.ActiveCommand;
            string navState = rover.controlMode == RoverControlMode.Manual
                ? "MANUAL_CONTROL"
                : (aiClient != null ? aiClient.NavigationState : "NAVIGATE_TO_WAYPOINT");
            string missionStatus = rover.controlMode == RoverControlMode.Manual
                ? "MANUAL"
                : (rover.runState == SimulationRunState.Paused ? "PAUSED" : (aiClient != null ? aiClient.MissionStatus : "ACTIVE"));

            _txtCommand.text = $"CMD: {cmd}   |   STATE: {navState}   |   MISSION: {missionStatus}";
            _cmdBadgeBg.color = navState == "MISSION_COMPLETE"
                ? new Color(0.10f, 0.56f, 0.42f, 0.96f)
                : cmd switch
                {
                    "FORWARD" => new Color(0.12f, 0.55f, 0.26f, 0.95f),
                    "LEFT" => new Color(0.12f, 0.46f, 0.72f, 0.95f),
                    "RIGHT" => new Color(0.72f, 0.48f, 0.10f, 0.95f),
                    "REVERSE" => new Color(0.80f, 0.34f, 0.08f, 0.95f),
                    _ => new Color(0.68f, 0.16f, 0.18f, 0.95f),
                };

            if (_txtModeBtn != null)
                _txtModeBtn.text = rover.controlMode == RoverControlMode.Autonomous ? "MODE: AUTO" : "MODE: MANUAL";

            Vector3 uPos = rover.transform.position;
            Vector3 rPos = rover.GetRoverNativePosition();
            float headingDeg = rover.transform.eulerAngles.y;

            string pyStatus = aiClient != null ? aiClient.ConnectionStatusText : "NO CLIENT";
            string obsType = aiClient != null ? FormatObstacleType(aiClient.DominantObstacleType) : "None";
            string recStatus = aiClient != null ? aiClient.RecoveryStatus : "IDLE";
            int maneuvers = aiClient != null ? aiClient.AvoidanceManeuvers : 0;
            int recAttempts = aiClient != null ? aiClient.RecoveryAttempts : 0;

            float accPct = aiClient != null ? aiClient.AccessibleCoveragePct : 0f;
            float totPct = aiClient != null ? aiClient.TotalTerrainCoveragePct : 0f;
            int expCells = aiClient != null ? aiClient.ExploredCells : 0;
            int unexpCells = aiClient != null ? aiClient.UnexploredCells : 0;
            int blkCells = aiClient != null ? aiClient.BlockedCells : 0;
            float expArea = aiClient != null ? aiClient.ExploredAreaM2 : 0f;
            float blkArea = aiClient != null ? aiClient.BlockedAreaM2 : 0f;
            float distM = (aiClient != null && aiClient.MissionDistanceM > 0.01f) ? aiClient.MissionDistanceM : rover.DistanceTravelledM;
            string wpLabel = aiClient != null ? aiClient.ActiveWaypointLabel : "N/A";
            string region = aiClient != null ? aiClient.CurrentRegion : "Region 1";
            float regPct = aiClient != null ? aiClient.CurrentRegionCompletionPct : 0f;
            float regTimeSec = aiClient != null ? aiClient.CurrentRegionTimeSec : 0f;
            bool isTrans = aiClient != null && aiClient.IsTransitioningRegion;
            float transSec = aiClient != null ? (isTrans ? aiClient.CurrentTransitionTimeSec : aiClient.LastRegionTransitionSec) : 0f;
            int doneRegions = aiClient != null ? aiClient.CompletedRegionsCount : 0;
            int totalRegions = aiClient != null ? aiClient.TotalRegionsCount : 4;
            int chunksVisited = aiClient != null ? aiClient.ChunksVisitedCount : 0;
            int hzTotal = aiClient != null ? aiClient.TotalHazardsDetected : 0;
            int hzAvoided = aiClient != null ? aiClient.TotalHazardsAvoided : 0;
            string transStr = isTrans
                ? $"Transitioning: {transSec:F1}s"
                : (transSec > 0.01f ? $"Last Transition: {transSec:F1}s" : "Last Transition: --");

            _txtMapFooter.text = $"Accessible: {accPct:F1}%  |  Total: {totPct:F1}%  |  Cells E:{expCells} U:{unexpCells} B:{blkCells}";

            string safetyStr = (aiClient != null && aiClient.NearestObstacleDistanceM >= 0f)
                ? $"L:{aiClient.LeftSafetyScore * 100f:F0}%({aiClient.LeftClearanceM:F1}m) | C:{aiClient.CenterSafetyScore * 100f:F0}%({aiClient.CenterClearanceM:F1}m) | R:{aiClient.RightSafetyScore * 100f:F0}%({aiClient.RightClearanceM:F1}m)"
                : "N/A";
            string cacheTag = (aiClient != null && aiClient.LastPerceptionCached) ? " [CACHED]" : "";
            string latStr = aiClient != null
                ? $"AI {aiClient.LastServerProcessingMs:F1} ms{cacheTag} | RTT {aiClient.LastRoundTripMs:F1} ms"
                : "N/A";
            string guardStr = rover.BoundaryBlocked
                ? "EDGE-GUARD"
                : (rover.BumperBlocked ? "FRONT-HIT" : (rover.RearBumperBlocked ? "REAR-HIT" : "CLEAR"));
            float noProgSec = aiClient != null ? aiClient.TimeSinceLastProgressSec : 0f;
            int spinBreaks = aiClient != null ? aiClient.SpinBreakCount : 0;
            string lastTurnWhy = aiClient != null ? aiClient.LastTurnOrStopReason : "None";
            string exportNote = (aiClient != null && !string.IsNullOrEmpty(aiClient.ExportStatusMessage))
                ? $"  |  {aiClient.ExportStatusMessage}"
                : "";

            string planState = aiClient != null ? aiClient.PathPlanningState : "ASTAR_READY";
            int astarCount = aiClient != null ? aiClient.AStarPlansCount : 0;
            float cteM = aiClient != null ? aiClient.CrossTrackErrorM : 0f;
            float hdgErr = aiClient != null ? aiClient.HeadingErrorDeg : 0f;
            int safeC = aiClient != null ? aiClient.SafeCells : 0;
            int cautC = aiClient != null ? aiClient.CautionCells : 0;
            int unkC = aiClient != null ? aiClient.UnknownCells : 0;
            int repVisits = aiClient != null ? aiClient.RepeatedCellVisits : 0;
            float planLenM = aiClient != null ? aiClient.PlannedRouteLengthM : 0f;

            float stopDistM = aiClient != null ? aiClient.SafeStoppingDistanceM : 2.05f;
            string avoidDir = aiClient != null ? aiClient.SelectedAvoidanceDirection : "NONE";
            string obsCoords = aiClient != null ? aiClient.NearestObstacleCoordsText : "None";
            string obsDistStr = (aiClient != null && aiClient.NearestObstacleDistanceM >= 0f && aiClient.NearestObstacleDistanceM < 15.9f)
                ? $"{aiClient.NearestObstacleDistanceM:F2}m"
                : "Clear";
            string bumperStr = rover.BumperObstacleDistanceM >= 0f
                ? $"{rover.BumperObstacleDistanceM:F2}m ({rover.BumperObstacleName})"
                : "Clear";

            _txtTelemetry.text =
                $"Mission    : {missionStatus}  |  Action: {cmd} ({navState})  |  Mode: {rover.controlMode}  |  FPS: {_fpsSmooth:F0}\n" +
                $"Path Plan  : {planState} (A*:{astarCount})  |  CTE: {cteM:F2}m  |  HdgErr: {hdgErr:+0.0;-0.0;0.0} deg  |  Route: {planLenM:F0}m\n" +
                $"Waypoint   : {wpLabel}\n" +
                $"Region     : {region} ({regPct:F0}% done, {doneRegions}/{totalRegions} regions)  |  On: {rover.CurrentTerrainChunk}\n" +
                $"RegionTime : In Region {regTimeSec:F1}s  |  {transStr}  |  Chunks: {chunksVisited}  |  Revisits: {repVisits}\n" +
                $"Coverage   : {accPct:F1}% Physical ({totPct:F1}% Total)  |  Exp {expCells} vs Unexp {unexpCells} | Grid S:{safeC} C:{cautC} B:{blkCells} U:{unkC}\n" +
                $"Area/Dist  : Explored {expArea:F0} m2 | Blocked {blkArea:F0} m2  |  Distance Travelled: {distM:F1} m\n" +
                $"Obstacle   : Type={obsType}  |  Dist={obsDistStr}  |  AvoidDir={avoidDir}  |  Coords={obsCoords}\n" +
                $"Stopping   : Speed={rover.CurrentSpeedMps:F2} m/s [{rover.ActiveSpeedMode}]  |  SafeStopDist={stopDistM:F2} m  |  Bumper={bumperStr}\n" +
                $"Collision  : State={rover.CollisionStateText} (Count={rover.CollisionCount})  |  Last={rover.LastCollisionEventSummary}\n" +
                $"Hazards    : Detected {hzTotal} (Avoided {hzAvoided})  |  Avoidance: {maneuvers}  |  Guard: {guardStr}\n" +
                $"Recovery   : No-Progress {noProgSec:F1}s | Attempts {recAttempts} ({recStatus}) | SpinBreaks {spinBreaks}\n" +
                $"Path Safety: {safetyStr}\n" +
                $"Python AI  : {pyStatus}  |  {latStr}{exportNote}\n" +
                $"Pose/Slope : Slope {rover.CurrentTerrainSlopeDeg:F1} deg | Unity({uPos.x:F1}, {uPos.y:F2}, {uPos.z:F1}m) Hdg {headingDeg:F0} deg | LuSNAR({rPos.x:F1},{rPos.y:F1},{rPos.z:F1}m) [C] Cam";

            _txtHazardBanner.text = $"Hazard Log : {(aiClient != null ? aiClient.LatestHazardSummary : "No AI client")}";
            _txtReason.text = $"Reason: {rover.ActiveCommandReason}  |  Last Turn/Stop: {lastTurnWhy}";
        }

        private RectTransform CreatePanel(string name, Transform parent, Vector2 aMin, Vector2 aMax, Vector2 pivot, Vector2 pos, Vector2 size, Color bg)
        {
            var go = new GameObject(name, typeof(RectTransform), typeof(Image));
            go.transform.SetParent(parent, false);
            var rt = go.GetComponent<RectTransform>();
            rt.anchorMin = aMin;
            rt.anchorMax = aMax;
            rt.pivot = pivot;
            rt.anchoredPosition = pos;
            rt.sizeDelta = size;
            go.GetComponent<Image>().color = bg;
            return rt;
        }

        private Text CreateText(string name, Transform parent, string content, int size, FontStyle style, Color col, TextAnchor align, Vector2 offsetMin, Vector2 offsetMax)
        {
            var go = new GameObject(name, typeof(RectTransform), typeof(Text));
            go.transform.SetParent(parent, false);
            var rt = go.GetComponent<RectTransform>();
            rt.anchorMin = Vector2.zero;
            rt.anchorMax = Vector2.one;
            rt.offsetMin = offsetMin;
            rt.offsetMax = offsetMax;
            var txt = go.GetComponent<Text>();
            txt.font = _uiFont;
            txt.text = content;
            txt.fontSize = size;
            txt.fontStyle = style;
            txt.color = col;
            txt.alignment = align;
            txt.horizontalOverflow = HorizontalWrapMode.Wrap;
            txt.verticalOverflow = VerticalWrapMode.Overflow;
            return txt;
        }

        private Text CreateButton(string name, Transform parent, string label, Vector2 anchoredPos, Vector2 size, Color bg, UnityEngine.Events.UnityAction onClick)
        {
            var go = new GameObject(name, typeof(RectTransform), typeof(Image), typeof(Button));
            go.transform.SetParent(parent, false);
            var rt = go.GetComponent<RectTransform>();
            rt.anchorMin = new Vector2(1, 0.5f);
            rt.anchorMax = new Vector2(1, 0.5f);
            rt.pivot = new Vector2(1, 0.5f);
            rt.anchoredPosition = anchoredPos;
            rt.sizeDelta = size;
            go.GetComponent<Image>().color = bg;
            var btn = go.GetComponent<Button>();
            btn.onClick.AddListener(onClick);
            return CreateText("Label", go.transform, label, 12, FontStyle.Bold, Color.white, TextAnchor.MiddleCenter, Vector2.zero, Vector2.zero);
        }

        private RawImage CreateFeedCard(string name, Transform parent, string title, float topY)
        {
            RectTransform card = CreatePanel(name, parent, new Vector2(0.5f, 1), new Vector2(0.5f, 1), new Vector2(0.5f, 1), new Vector2(0, topY), new Vector2(284, 310), new Color(0.09f, 0.11f, 0.16f, 0.95f));
            CreateText("Header", card, title, 12, FontStyle.Bold, new Color(0.80f, 0.88f, 0.98f), TextAnchor.UpperLeft, new Vector2(8, 0), new Vector2(-8, -6));
            var imgGo = new GameObject("Feed", typeof(RectTransform), typeof(RawImage));
            imgGo.transform.SetParent(card, false);
            var rt = imgGo.GetComponent<RectTransform>();
            rt.anchorMin = new Vector2(0.5f, 0);
            rt.anchorMax = new Vector2(0.5f, 0);
            rt.pivot = new Vector2(0.5f, 0);
            rt.anchoredPosition = new Vector2(0, 8);
            rt.sizeDelta = new Vector2(270, 270);
            return imgGo.GetComponent<RawImage>();
        }
    }
}
