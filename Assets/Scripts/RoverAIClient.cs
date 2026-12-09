using System;
using System.Collections;
using System.Globalization;
using System.Text;
using UnityEngine;
using UnityEngine.Networking;

namespace LunarRoverSim
{
    [Serializable]
    public class DepthResultJson
    {
        public float min_m;
        public float median_m;
        public float max_m;
        public string backend;
        public bool is_relative_only;
        public string calibration_status;
        public string units;
    }

    [Serializable]
    public class ObstacleResultJson
    {
        public int count;
        public float nearest_distance_m;
        public float left_distance_m;
        public float center_distance_m;
        public float right_distance_m;
        public float left_safety_score;
        public float center_safety_score;
        public float right_safety_score;
        public string left_hazard_type;
        public string center_hazard_type;
        public string right_hazard_type;
        public bool pothole_detected;
        public float pothole_ratio;
        public bool has_large_center_obstacle;
        public bool center_blocked;
        public bool emergency_stop;
        public float steep_terrain_ratio;
        public float[] nearest_rover_xyz;
        public float[] nearest_world_xyz;
        public string coordinate_frame;
    }

    [Serializable]
    public class WaypointJson
    {
        public int cell_id;
        public int row;
        public int col;
        public float x;
        public float y;
        public float z;
        public float distance_m;
        public string chunk_name;
        public int region_id;
        public string region_name;
    }

    [Serializable]
    public class ExplorationResultJson
    {
        public string mission_status;
        public float cell_size_m;
        public int explored_cells;
        public int in_progress_cells;
        public int unexplored_cells;
        public int blocked_cells;
        public int safe_cells;
        public int caution_cells;
        public int unknown_cells;
        public int accessible_cells_total;
        public int terrain_cells_total;
        public float accessible_coverage_pct;
        public float total_terrain_coverage_pct;
        public float explored_area_m2;
        public float blocked_area_m2;
        public float total_terrain_area_m2;
        public float distance_travelled_m;
        public float planned_route_length_m;
        public int waypoints_completed;
        public int replans_count;
        public int astar_plans_count;
        public string path_planning_state;
        public float cross_track_error_m;
        public float heading_error_deg;
        public int repeated_cell_visits;
        public int chunks_visited_count;
        public string current_chunk;
        public string current_region;
        public int current_region_id;
        public float current_region_completion_pct;
        public float current_region_time_s;
        public bool is_transitioning_region;
        public float current_transition_time_s;
        public float last_region_transition_s;
        public int completed_regions_count;
        public int total_regions_count;
        public float mission_elapsed_s;
        public WaypointJson active_waypoint;
    }

    [Serializable]
    public class HazardStatusCountsJson
    {
        public int DETECTED;
        public int AVOIDING;
        public int AVOIDED;
    }

    [Serializable]
    public class HazardItemJson
    {
        public string hazard_id;
        public string hazard_type;
        public string coordinate_frame;
        public float[] estimated_world_xyz;
        public float distance_m;
        public string severity;
        public float confidence;
        public string first_detected_at;
        public string avoidance_action;
        public string status;
    }

    [Serializable]
    public class HazardsSummaryJson
    {
        public string coordinate_frame;
        public int total_detected;
        public HazardStatusCountsJson status_counts;
        public HazardItemJson latest_hazard;
    }

    [Serializable]
    public class AIAnalyzeResponse
    {
        public string status;
        public int frame_id;
        public string timestamp;
        public float processing_time_ms;
        public float depth_inference_ms;
        public bool perception_cached;
        public string command;
        public string navigation_state;
        public bool pivot_in_place;
        public float recommended_speed_mps;
        public float steer_ratio;
        public string speed_mode;
        public bool has_lookahead;
        public float lookahead_x;
        public float lookahead_z;
        public float heading_error_deg;
        public float cross_track_error_m;
        public string path_planning_state;
        public string reason;
        public float time_since_last_progress_s;
        public string last_turn_or_stop_reason;
        public int spin_break_count;
        public string dominant_obstacle_type;
        public float safe_stopping_distance_m;
        public string selected_avoidance_direction;
        public float[] nearest_obstacle_rover_xyz;
        public float[] nearest_obstacle_world_xyz;
        public string obstacle_coordinate_frame;
        public string recovery_status;
        public int recovery_attempts;
        public int avoidance_maneuvers;
        public DepthResultJson depth;
        public ObstacleResultJson obstacles;
        public ExplorationResultJson exploration;
        public HazardsSummaryJson hazards;
        public string depth_map_b64;
        public string obstacle_overlay_b64;
        public string exploration_map_b64;
    }

    /// <summary>
    /// HTTP REST client connecting Unity 6 to the Python Full-Coverage Exploration AI server
    /// (C:\LunarData\rover_ai\server.py on http://127.0.0.1:5055).
    /// Sends camera frames + rover bumper/boundary/pose telemetry, receives 14-state exploration
    /// commands, terrain coverage metrics, hazard registry updates, and top-down coverage map.
    /// Enforces fail-safe STOP if Python is unreachable or returns invalid data.
    /// </summary>
    public class RoverAIClient : MonoBehaviour
    {
        [Header("Python AI Server")]
        public string serverBaseUrl = "http://127.0.0.1:5055";
        public float requestIntervalSec = 0.15f;    // ~6.6 Hz crisp AI control & avoidance rate
        public int visualUpdateEveryN = 2;          // refresh dashboard PNGs every 2nd tick (~3.3 Hz) to slash HTTP/PNG latency
        public int requestTimeoutSec = 4;
        public float reconnectIntervalSec = 2.0f;

        [Header("Component References")]
        public LunarRoverController roverController;
        public RoverCameraCapture cameraCapture;

        // Live connection & navigation telemetry
        public bool IsConnected { get; private set; }
        public string ConnectionStatusText { get; private set; } = "CONNECTING...";
        public string LastCommand { get; private set; } = "STOP";
        public string NavigationState { get; private set; } = "NAVIGATE_TO_WAYPOINT";
        public string LastReason { get; private set; } = "Waiting for Python AI server";
        public string DominantObstacleType { get; private set; } = "none";
        public float SafeStoppingDistanceM { get; private set; } = 2.05f;
        public string SelectedAvoidanceDirection { get; private set; } = "NONE";
        public string NearestObstacleCoordsText { get; private set; } = "None";
        public string ObstacleCoordinateFrame { get; private set; } = "Unity World Estimate (m, Non-GPS)";
        public string RecoveryStatus { get; private set; } = "IDLE";
        public int RecoveryAttempts { get; private set; }
        public int AvoidanceManeuvers { get; private set; }
        public float TimeSinceLastProgressSec { get; private set; }
        public string LastTurnOrStopReason { get; private set; } = "None";
        public int SpinBreakCount { get; private set; }
        public int ActiveWaypointId { get; private set; } = -1;
        public float DistanceToWaypointM { get; private set; } = -1f;
        public float LastServerProcessingMs { get; private set; }
        public float LastRoundTripMs { get; private set; }

        // Perception clearances & scores
        public float NearestObstacleDistanceM { get; private set; } = -1f;
        public float LeftClearanceM { get; private set; } = -1f;
        public float CenterClearanceM { get; private set; } = -1f;
        public float RightClearanceM { get; private set; } = -1f;
        public float LeftSafetyScore { get; private set; } = 1f;
        public float CenterSafetyScore { get; private set; } = 1f;
        public float RightSafetyScore { get; private set; } = 1f;
        public bool PotholeDetected { get; private set; }
        public int DetectedObstacleCount { get; private set; }
        public string DepthBackend { get; private set; } = "N/A";
        public string CalibrationStatus { get; private set; } = "N/A";
        public string DistanceUnits { get; private set; } = "m";

        // Full terrain exploration coverage telemetry
        public string MissionStatus { get; private set; } = "ACTIVE";
        public float AccessibleCoveragePct { get; private set; }
        public float TotalTerrainCoveragePct { get; private set; }
        public int ExploredCells { get; private set; }
        public int UnexploredCells { get; private set; }
        public int BlockedCells { get; private set; }
        public int SafeCells { get; private set; }
        public int CautionCells { get; private set; }
        public int UnknownCells { get; private set; }
        public float PlannedRouteLengthM { get; private set; }
        public int AStarPlansCount { get; private set; }
        public string PathPlanningState { get; private set; } = "ASTAR_READY";
        public float CrossTrackErrorM { get; private set; }
        public float HeadingErrorDeg { get; private set; }
        public int RepeatedCellVisits { get; private set; }
        public float ExploredAreaM2 { get; private set; }
        public float BlockedAreaM2 { get; private set; }
        public float MissionDistanceM { get; private set; }
        public int WaypointsCompleted { get; private set; }
        public int ChunksVisitedCount { get; private set; }
        public string CurrentRegion { get; private set; } = "Region 1: Near-Field Regolith";
        public float CurrentRegionCompletionPct { get; private set; }
        public float CurrentRegionTimeSec { get; private set; }
        public bool IsTransitioningRegion { get; private set; }
        public float CurrentTransitionTimeSec { get; private set; }
        public float LastRegionTransitionSec { get; private set; }
        public int CompletedRegionsCount { get; private set; }
        public int TotalRegionsCount { get; private set; } = 4;
        public float MissionElapsedSec { get; private set; }
        public bool LastPerceptionCached { get; private set; }
        public string CurrentSpeedMode { get; private set; } = "STOP";
        public float RecommendedSpeedMps { get; private set; }
        public string CurrentPlannerChunk { get; private set; } = "lunar_chunk_04";
        public string ActiveWaypointLabel { get; private set; } = "Initializing...";

        // Hazard registry telemetry
        public int TotalHazardsDetected { get; private set; }
        public int TotalHazardsAvoided { get; private set; }
        public string LatestHazardSummary { get; private set; } = "No hazards logged yet";
        public string ExportStatusMessage { get; private set; } = "";

        // Live visualization textures (reused in place — zero per-frame allocations)
        public Texture2D DepthMapTexture { get; private set; }
        public Texture2D ObstacleOverlayTexture { get; private set; }
        public Texture2D ExplorationMapTexture { get; private set; }

        private bool _requestInFlight;
        private float _nextSendTime;
        private string _lastLoggedError;
        private int _sentFrameCounter;

        private void Awake()
        {
            DepthMapTexture = new Texture2D(256, 256, TextureFormat.RGB24, false);
            ObstacleOverlayTexture = new Texture2D(256, 256, TextureFormat.RGB24, false);
            ExplorationMapTexture = new Texture2D(320, 320, TextureFormat.RGB24, false);
            FillPlaceholder(DepthMapTexture, new Color32(18, 22, 32, 255));
            FillPlaceholder(ObstacleOverlayTexture, new Color32(18, 22, 32, 255));
            FillPlaceholder(ExplorationMapTexture, new Color32(12, 16, 24, 255));

            if (roverController == null) roverController = GetComponent<LunarRoverController>();
            if (cameraCapture == null) cameraCapture = GetComponent<RoverCameraCapture>();
        }

        private static void FillPlaceholder(Texture2D tex, Color32 col)
        {
            var pixels = new Color32[tex.width * tex.height];
            for (int i = 0; i < pixels.Length; i++) pixels[i] = col;
            tex.SetPixels32(pixels);
            tex.Apply();
        }

        private void Update()
        {
            if (roverController == null || cameraCapture == null) return;
            if (roverController.runState == SimulationRunState.Paused) return;
            if (_requestInFlight || Time.unscaledTime < _nextSendTime) return;

            if (!IsConnected)
                StartCoroutine(CheckHealthAndReconnect());
            else
                StartCoroutine(SendFrameToPython());
        }

        public void RequestServerReset()
        {
            NavigationState = "NAVIGATE_TO_WAYPOINT";
            MissionStatus = "ACTIVE";
            RecoveryStatus = "IDLE";
            RecoveryAttempts = 0;
            AvoidanceManeuvers = 0;
            DominantObstacleType = "none";
            AccessibleCoveragePct = 0f;
            TotalTerrainCoveragePct = 0f;
            ExploredCells = 0;
            MissionDistanceM = 0f;
            WaypointsCompleted = 0;
            CurrentRegionCompletionPct = 0f;
            CurrentRegionTimeSec = 0f;
            IsTransitioningRegion = false;
            CurrentTransitionTimeSec = 0f;
            LastRegionTransitionSec = 0f;
            CompletedRegionsCount = 0;
            MissionElapsedSec = 0f;
            _sentFrameCounter = 0;
            TotalHazardsDetected = 0;
            TotalHazardsAvoided = 0;
            LatestHazardSummary = "Mission reset — scanning reconstructed terrain";
            ExportStatusMessage = "";
            if (IsConnected)
                StartCoroutine(SendPostCoroutine($"{serverBaseUrl}/reset", null));
        }

        public void RequestMissionExport()
        {
            if (!IsConnected)
            {
                ExportStatusMessage = "Export unavailable: AI server disconnected";
                return;
            }
            ExportStatusMessage = "Exporting mission CSV/JSON...";
            StartCoroutine(SendPostCoroutine($"{serverBaseUrl}/export", ok =>
            {
                ExportStatusMessage = ok
                    ? "Saved mission JSON & CSV to C:\\LunarData\\logs\\mission_reports\\"
                    : "Mission export failed";
            }));
        }

        private IEnumerator SendPostCoroutine(string url, Action<bool> onDone)
        {
            using var req = new UnityWebRequest(url, "POST");
            req.uploadHandler = new UploadHandlerRaw(Encoding.UTF8.GetBytes("{}"));
            req.downloadHandler = new DownloadHandlerBuffer();
            req.SetRequestHeader("Content-Type", "application/json");
            req.timeout = requestTimeoutSec;
            yield return req.SendWebRequest();
            onDone?.Invoke(req.result == UnityWebRequest.Result.Success);
        }

        private IEnumerator CheckHealthAndReconnect()
        {
            _requestInFlight = true;
            using var req = UnityWebRequest.Get($"{serverBaseUrl}/health");
            req.timeout = requestTimeoutSec;
            yield return req.SendWebRequest();

            if (req.result == UnityWebRequest.Result.Success)
            {
                IsConnected = true;
                ConnectionStatusText = "CONNECTED";
                _lastLoggedError = null;
                _nextSendTime = Time.unscaledTime + 0.05f;
            }
            else
            {
                TriggerSafeStop($"DISCONNECTED - SAFE STOP ({req.error})");
                _nextSendTime = Time.unscaledTime + reconnectIntervalSec;
            }
            _requestInFlight = false;
        }

        private IEnumerator SendFrameToPython()
        {
            _requestInFlight = true;
            yield return new WaitForEndOfFrame();
            float tStart = Time.realtimeSinceStartup;

            byte[] pngBytes = cameraCapture.CapturePngFrame(out int frameId);
            if (pngBytes == null || pngBytes.Length == 0)
            {
                TriggerSafeStop("CAMERA CAPTURE EMPTY - SAFE STOP");
                _nextSendTime = Time.unscaledTime + requestIntervalSec;
                _requestInFlight = false;
                yield break;
            }

            Vector3 uPos = roverController.transform.position;
            float yawDeg = roverController.transform.eulerAngles.y;
            _sentFrameCounter++;
            int visCadence = Mathf.Max(1, visualUpdateEveryN);
            bool wantVisuals = (_sentFrameCounter == 1) || (_sentFrameCounter % visCadence == 0)
                || NavigationState == "AVOID_LEFT" || NavigationState == "AVOID_RIGHT" || NavigationState == "REVERSE";

            WWWForm form = new WWWForm();
            form.AddBinaryData("image", pngBytes, $"rover_{frameId:D5}.png", "image/png");
            form.AddField("frame_id", frameId.ToString());
            form.AddField("timestamp", DateTime.UtcNow.ToString("O"));
            form.AddField("source_domain", "unity");
            form.AddField("include_images", wantVisuals ? "true" : "false");
            form.AddField("include_map", wantVisuals ? "true" : "false");
            form.AddField("bumper_blocked", roverController.BumperBlocked ? "true" : "false");
            form.AddField("rear_bumper_blocked", roverController.RearBumperBlocked ? "true" : "false");
            form.AddField("boundary_blocked", roverController.BoundaryBlocked ? "true" : "false");
            form.AddField("rover_speed_mps", roverController.CurrentSpeedMps.ToString("F3", CultureInfo.InvariantCulture));
            form.AddField("is_colliding", roverController.IsColliding ? "true" : "false");
            form.AddField("bumper_distance_m", roverController.BumperObstacleDistanceM.ToString("F3", CultureInfo.InvariantCulture));
            form.AddField("collision_object", roverController.LastCollisionObject ?? "NONE");
            form.AddField("rover_x", uPos.x.ToString("F3", CultureInfo.InvariantCulture));
            form.AddField("rover_y", uPos.y.ToString("F3", CultureInfo.InvariantCulture));
            form.AddField("rover_z", uPos.z.ToString("F3", CultureInfo.InvariantCulture));
            form.AddField("rover_yaw", yawDeg.ToString("F2", CultureInfo.InvariantCulture));

            using var req = UnityWebRequest.Post($"{serverBaseUrl}/analyze", form);
            req.timeout = requestTimeoutSec;
            yield return req.SendWebRequest();

            LastRoundTripMs = (Time.realtimeSinceStartup - tStart) * 1000.0f;

            if (req.result != UnityWebRequest.Result.Success)
            {
                IsConnected = false;
                TriggerSafeStop($"DISCONNECTED - SAFE STOP ({req.error})");
                _nextSendTime = Time.unscaledTime + reconnectIntervalSec;
                _requestInFlight = false;
                yield break;
            }

            try
            {
                string body = req.downloadHandler.text;
                var resp = JsonUtility.FromJson<AIAnalyzeResponse>(body);
                if (resp == null || resp.status != "ok" || string.IsNullOrEmpty(resp.command))
                {
                    TriggerSafeStop("INVALID AI RESPONSE - SAFE STOP");
                }
                else
                {
                    IsConnected = true;
                    ConnectionStatusText = "CONNECTED";
                    _lastLoggedError = null;
                    LastCommand = resp.command.ToUpperInvariant();
                    NavigationState = string.IsNullOrEmpty(resp.navigation_state) ? "EXPLORE" : resp.navigation_state.ToUpperInvariant();
                    LastReason = resp.reason ?? "";
                    DominantObstacleType = string.IsNullOrEmpty(resp.dominant_obstacle_type) ? "none" : resp.dominant_obstacle_type;
                    SafeStoppingDistanceM = resp.safe_stopping_distance_m > 0.1f ? resp.safe_stopping_distance_m : 2.05f;
                    SelectedAvoidanceDirection = string.IsNullOrEmpty(resp.selected_avoidance_direction) ? "NONE" : resp.selected_avoidance_direction.ToUpperInvariant();
                    ObstacleCoordinateFrame = string.IsNullOrEmpty(resp.obstacle_coordinate_frame)
                        ? "Unity World Estimate (m, Non-GPS)"
                        : resp.obstacle_coordinate_frame;
                    if (resp.nearest_obstacle_world_xyz != null && resp.nearest_obstacle_world_xyz.Length >= 3)
                    {
                        NearestObstacleCoordsText = $"({resp.nearest_obstacle_world_xyz[0]:F1}, {resp.nearest_obstacle_world_xyz[1]:F2}, {resp.nearest_obstacle_world_xyz[2]:F1}m) [Unity Est]";
                    }
                    else if (resp.nearest_obstacle_rover_xyz != null && resp.nearest_obstacle_rover_xyz.Length >= 3)
                    {
                        NearestObstacleCoordsText = $"({resp.nearest_obstacle_rover_xyz[0]:F1}, {resp.nearest_obstacle_rover_xyz[1]:F1}, {resp.nearest_obstacle_rover_xyz[2]:F2}m) [Rover Frm]";
                    }
                    else
                    {
                        NearestObstacleCoordsText = "None";
                    }
                    RecoveryStatus = string.IsNullOrEmpty(resp.recovery_status) ? "IDLE" : resp.recovery_status;
                    RecoveryAttempts = resp.recovery_attempts;
                    AvoidanceManeuvers = resp.avoidance_maneuvers;
                    TimeSinceLastProgressSec = resp.time_since_last_progress_s;
                    LastTurnOrStopReason = string.IsNullOrEmpty(resp.last_turn_or_stop_reason) ? LastTurnOrStopReason : resp.last_turn_or_stop_reason;
                    SpinBreakCount = resp.spin_break_count;
                    LastServerProcessingMs = resp.processing_time_ms;
                    LastPerceptionCached = resp.perception_cached;
                    RecommendedSpeedMps = resp.recommended_speed_mps;
                    CurrentSpeedMode = string.IsNullOrEmpty(resp.speed_mode) ? "NORMAL" : resp.speed_mode.ToUpperInvariant();
                    HeadingErrorDeg = resp.heading_error_deg;
                    CrossTrackErrorM = resp.cross_track_error_m;
                    if (!string.IsNullOrEmpty(resp.path_planning_state))
                        PathPlanningState = resp.path_planning_state;

                    if (resp.depth != null)
                    {
                        DepthBackend = resp.depth.backend ?? "N/A";
                        CalibrationStatus = resp.depth.calibration_status ?? "N/A";
                        DistanceUnits = resp.depth.units ?? "m";
                    }

                    if (resp.obstacles != null)
                    {
                        DetectedObstacleCount = resp.obstacles.count;
                        NearestObstacleDistanceM = resp.obstacles.nearest_distance_m;
                        LeftClearanceM = resp.obstacles.left_distance_m;
                        CenterClearanceM = resp.obstacles.center_distance_m;
                        RightClearanceM = resp.obstacles.right_distance_m;
                        LeftSafetyScore = resp.obstacles.left_safety_score;
                        CenterSafetyScore = resp.obstacles.center_safety_score;
                        RightSafetyScore = resp.obstacles.right_safety_score;
                        PotholeDetected = resp.obstacles.pothole_detected;
                    }

                    if (resp.exploration != null)
                    {
                        MissionStatus = string.IsNullOrEmpty(resp.exploration.mission_status) ? "ACTIVE" : resp.exploration.mission_status;
                        AccessibleCoveragePct = resp.exploration.accessible_coverage_pct;
                        TotalTerrainCoveragePct = resp.exploration.total_terrain_coverage_pct;
                        ExploredCells = resp.exploration.explored_cells;
                        UnexploredCells = resp.exploration.unexplored_cells;
                        BlockedCells = resp.exploration.blocked_cells;
                        SafeCells = resp.exploration.safe_cells;
                        CautionCells = resp.exploration.caution_cells;
                        UnknownCells = resp.exploration.unknown_cells;
                        PlannedRouteLengthM = resp.exploration.planned_route_length_m;
                        AStarPlansCount = resp.exploration.astar_plans_count;
                        if (!string.IsNullOrEmpty(resp.exploration.path_planning_state))
                            PathPlanningState = resp.exploration.path_planning_state;
                        RepeatedCellVisits = resp.exploration.repeated_cell_visits;
                        ExploredAreaM2 = resp.exploration.explored_area_m2;
                        BlockedAreaM2 = resp.exploration.blocked_area_m2;
                        MissionDistanceM = resp.exploration.distance_travelled_m;
                        WaypointsCompleted = resp.exploration.waypoints_completed;
                        ChunksVisitedCount = resp.exploration.chunks_visited_count;
                        CurrentRegion = string.IsNullOrEmpty(resp.exploration.current_region) ? CurrentRegion : resp.exploration.current_region;
                        CurrentRegionCompletionPct = resp.exploration.current_region_completion_pct;
                        CurrentRegionTimeSec = resp.exploration.current_region_time_s;
                        IsTransitioningRegion = resp.exploration.is_transitioning_region;
                        CurrentTransitionTimeSec = resp.exploration.current_transition_time_s;
                        LastRegionTransitionSec = resp.exploration.last_region_transition_s;
                        CompletedRegionsCount = resp.exploration.completed_regions_count;
                        TotalRegionsCount = resp.exploration.total_regions_count > 0 ? resp.exploration.total_regions_count : TotalRegionsCount;
                        MissionElapsedSec = resp.exploration.mission_elapsed_s;
                        CurrentPlannerChunk = string.IsNullOrEmpty(resp.exploration.current_chunk) ? CurrentPlannerChunk : resp.exploration.current_chunk;

                        if (resp.exploration.active_waypoint != null && resp.exploration.active_waypoint.cell_id >= 0 && MissionStatus != "MISSION_COMPLETE")
                        {
                            var wp = resp.exploration.active_waypoint;
                            ActiveWaypointId = wp.cell_id;
                            DistanceToWaypointM = wp.distance_m;
                            ActiveWaypointLabel = $"WP#{wp.cell_id} ({wp.x:F1}, {wp.z:F1}m) d={wp.distance_m:F1}m [{wp.chunk_name}]";
                        }
                        else if (MissionStatus == "MISSION_COMPLETE")
                        {
                            ActiveWaypointId = -1;
                            DistanceToWaypointM = 0f;
                            ActiveWaypointLabel = "ALL ACCESSIBLE CELLS COMPLETED";
                        }
                    }

                    if (resp.hazards != null)
                    {
                        TotalHazardsDetected = resp.hazards.total_detected;
                        if (resp.hazards.status_counts != null)
                            TotalHazardsAvoided = resp.hazards.status_counts.AVOIDED;
                        if (resp.hazards.latest_hazard != null && !string.IsNullOrEmpty(resp.hazards.latest_hazard.hazard_id))
                        {
                            var hz = resp.hazards.latest_hazard;
                            string xyz = (hz.estimated_world_xyz != null && hz.estimated_world_xyz.Length >= 3)
                                ? $"Est.Unity({hz.estimated_world_xyz[0]:F1}, {hz.estimated_world_xyz[1]:F1}, {hz.estimated_world_xyz[2]:F1}m)"
                                : "Est.Unity(N/A)";
                            LatestHazardSummary = $"{hz.hazard_id} [{hz.status}] {hz.hazard_type} ({hz.severity}, {hz.confidence * 100f:F0}%) @ {xyz} [Non-GPS]";
                        }
                    }

                    if (!string.IsNullOrEmpty(resp.depth_map_b64))
                    {
                        DepthMapTexture.LoadImage(Convert.FromBase64String(resp.depth_map_b64), false);
                    }
                    if (!string.IsNullOrEmpty(resp.obstacle_overlay_b64))
                    {
                        ObstacleOverlayTexture.LoadImage(Convert.FromBase64String(resp.obstacle_overlay_b64), false);
                    }
                    if (!string.IsNullOrEmpty(resp.exploration_map_b64))
                    {
                        ExplorationMapTexture.LoadImage(Convert.FromBase64String(resp.exploration_map_b64), false);
                    }

                    roverController.SetAutonomousCommand(
                        LastCommand,
                        LastReason,
                        resp.pivot_in_place,
                        resp.recommended_speed_mps > 0f ? resp.recommended_speed_mps : -1f,
                        resp.steer_ratio,
                        CurrentSpeedMode,
                        resp.has_lookahead,
                        resp.lookahead_x,
                        resp.lookahead_z);
                }
            }
            catch (Exception ex)
            {
                TriggerSafeStop($"PARSE ERROR - SAFE STOP ({ex.Message})");
            }

            _nextSendTime = Time.unscaledTime + requestIntervalSec;
            _requestInFlight = false;
        }

        private void TriggerSafeStop(string statusMsg)
        {
            ConnectionStatusText = statusMsg;
            NavigationState = "SAFE_STOP";
            RecoveryStatus = statusMsg;
            LastCommand = "STOP";
            LastReason = statusMsg;
            if (_lastLoggedError != statusMsg)
            {
                _lastLoggedError = statusMsg;
                Debug.LogWarning($"[RoverAIClient] {statusMsg}");
            }
            if (roverController != null)
                roverController.SetAutonomousCommand("STOP", statusMsg, pivotInPlace: false);
        }

        private void OnDestroy()
        {
            if (DepthMapTexture != null) Destroy(DepthMapTexture);
            if (ObstacleOverlayTexture != null) Destroy(ObstacleOverlayTexture);
            if (ExplorationMapTexture != null) Destroy(ExplorationMapTexture);
        }
    }
}
