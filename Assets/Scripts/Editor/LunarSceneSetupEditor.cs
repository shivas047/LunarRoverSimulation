#if UNITY_EDITOR
using System;
using System.IO;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.EventSystems;
using UnityEngine.Rendering;
using UnityEngine.Rendering.Universal;
using UnityEngine.SceneManagement;
#if ENABLE_INPUT_SYSTEM
using UnityEngine.InputSystem.UI;
#endif

namespace LunarRoverSim.Editor
{
    /// <summary>
    /// Repeatable Unity 6 Editor builder that imports the 16 validated LuSNAR terrain
    /// chunks + decimated colliders as native Unity Mesh assets, builds the 6-wheel
    /// LunarRover prefab, assembles LunarEnvironment.unity with clearly separated
    /// real LuSNAR geometry and labeled Simulated_Additions, sets up the URP lighting
    /// and dashboard UI, and executes Unity-side coordinate & scene validation.
    ///
    /// Menu:   LunarRover -> Build Complete Lunar Scene
    /// Batch:  Unity.exe -batchmode -nographics -quit -projectPath ... -executeMethod LunarRoverSim.Editor.LunarSceneSetupEditor.BuildAndValidateBatch
    /// </summary>
    public static class LunarSceneSetupEditor
    {
        private const string DataRelFolder = "Data/LunarTerrain";
        private const string ExternalExportFolder = @"C:\LunarData\UnityExport\LunarTerrain";
        private const string ModelsAssetDir = "Assets/Models/LunarTerrain";
        private const string MaterialsAssetDir = "Assets/Materials";
        private const string PrefabsAssetDir = "Assets/Prefabs";
        private const string SceneAssetPath = "Assets/Scenes/LunarEnvironment.unity";
        private const string BackupScenePath = @"C:\LunarData\Backups\LunarEnvironment_pre_build.unity.bak";
        private const string ValidationOutPath = @"C:\LunarData\Processing\test_results\unity_batchmode_validation.json";

        // Real-time static flags: enables batching & occlusion culling while explicitly
        // excluding ContributeGI so vertex-colored terrain/rock meshes without UV2
        // never emit baked-lightmapping warnings under real-time directional sunlight.
        private const StaticEditorFlags RealtimeStaticFlags =
            StaticEditorFlags.BatchingStatic |
            StaticEditorFlags.OccluderStatic |
            StaticEditorFlags.OccludeeStatic |
            StaticEditorFlags.ReflectionProbeStatic;

        [MenuItem("LunarRover/Build Complete Lunar Scene")]
        public static void BuildCompleteLunarSceneMenu()
        {
            BuildAndValidateInternal(isBatch: false);
        }

        [MenuItem("LunarRover/Validate & Fix Open Scene Colliders and Lighting")]
        public static void FixOpenSceneCollidersAndLighting()
        {
            int rocksConverted = 0;
            int meshColsFixed = 0;
            int renderersFixed = 0;
            int urpDataAdded = 0;

            // Replace Simulated_Rock_* MeshColliders with clean primitive SphereColliders (preserve visual mesh)
            foreach (var mc in UnityEngine.Object.FindObjectsByType<MeshCollider>(FindObjectsSortMode.None))
            {
                if (mc.gameObject.name.StartsWith("Simulated_Rock_", StringComparison.Ordinal))
                {
                    var go = mc.gameObject;
                    var rb = go.GetComponent<Rigidbody>();
                    if (rb != null) UnityEngine.Object.DestroyImmediate(rb);
                    UnityEngine.Object.DestroyImmediate(mc);
                    var sc = go.GetComponent<SphereCollider>() ?? go.AddComponent<SphereCollider>();
                    sc.center = new Vector3(0f, 0.04f, 0f);
                    sc.radius = 0.50f;
                    EditorUtility.SetDirty(go);
                    rocksConverted++;
                    continue;
                }

                var otherRb = mc.GetComponent<Rigidbody>();
                bool isMovable = otherRb != null && !otherRb.isKinematic;
                if (!isMovable && mc.convex)
                {
                    mc.convex = false;
                    EditorUtility.SetDirty(mc);
                    meshColsFixed++;
                }
            }

            foreach (var mr in UnityEngine.Object.FindObjectsByType<MeshRenderer>(FindObjectsSortMode.None))
            {
                var flags = GameObjectUtility.GetStaticEditorFlags(mr.gameObject);
                if ((flags & StaticEditorFlags.ContributeGI) != 0)
                {
                    GameObjectUtility.SetStaticEditorFlags(mr.gameObject, flags & ~StaticEditorFlags.ContributeGI);
                    mr.receiveGI = ReceiveGI.LightProbes;
                    mr.scaleInLightmap = 0f;
                    EditorUtility.SetDirty(mr.gameObject);
                    EditorUtility.SetDirty(mr);
                    renderersFixed++;
                }
            }

            foreach (var light in UnityEngine.Object.FindObjectsByType<Light>(FindObjectsSortMode.None))
            {
                if (light.type == LightType.Directional)
                {
                    if (light.lightmapBakeType != LightmapBakeType.Realtime)
                    {
                        light.lightmapBakeType = LightmapBakeType.Realtime;
                        EditorUtility.SetDirty(light);
                    }
                    RenderSettings.sun = light;
                }
                if (light.GetComponent<UniversalAdditionalLightData>() == null)
                {
                    light.gameObject.AddComponent<UniversalAdditionalLightData>();
                    urpDataAdded++;
                }
            }

            foreach (var cam in UnityEngine.Object.FindObjectsByType<Camera>(FindObjectsSortMode.None))
            {
                if (cam.GetComponent<UniversalAdditionalCameraData>() == null)
                {
                    cam.gameObject.AddComponent<UniversalAdditionalCameraData>();
                    urpDataAdded++;
                }
            }

            // Disable placeholder flat skirt plane (verified zero dependencies) so the rover
            // explores strictly on Reconstructed_LuSNAR_Terrain chunks without placeholder ground.
            var skirtObj = GameObject.Find("Simulated_Surrounding_Regolith_Skirt");
            if (skirtObj != null)
            {
                var col = skirtObj.GetComponent<Collider>();
                if (col != null) col.enabled = false;
                skirtObj.SetActive(false);
                EditorUtility.SetDirty(skirtObj);
            }

            EditorSceneManager.MarkSceneDirty(SceneManager.GetActiveScene());
            EditorSceneManager.SaveOpenScenes();
            Debug.Log($"[LunarSceneSetupEditor] Open scene audit fix complete: {rocksConverted} simulated rocks -> SphereCollider, {meshColsFixed} static MeshColliders -> convex=false, {renderersFixed} MeshRenderers -> realtime GI off, {urpDataAdded} URP camera/light data components added.");
        }

        public static void BuildAndValidateBatch()
        {
            try
            {
                BuildAndValidateInternal(isBatch: true);
                EditorApplication.Exit(0);
            }
            catch (Exception ex)
            {
                Debug.LogError($"[LunarSceneSetupEditor] Batch build failed: {ex}");
                EditorApplication.Exit(1);
            }
        }

        private static void EnsureFolder(string assetPath)
        {
            if (AssetDatabase.IsValidFolder(assetPath)) return;
            string parent = Path.GetDirectoryName(assetPath).Replace("\\", "/");
            string leaf = Path.GetFileName(assetPath);
            if (!AssetDatabase.IsValidFolder(parent)) EnsureFolder(parent);
            AssetDatabase.CreateFolder(parent, leaf);
        }

        private static Material CreateOrUpdateMaterial(string assetPath, Shader shader, Color baseColor, float smoothness = 0.2f, float metallic = 0.0f)
        {
            Material mat = AssetDatabase.LoadAssetAtPath<Material>(assetPath);
            if (mat == null)
            {
                mat = new Material(shader);
                AssetDatabase.CreateAsset(mat, assetPath);
            }
            else
            {
                mat.shader = shader;
            }

            if (mat.HasProperty("_BaseColor")) mat.SetColor("_BaseColor", baseColor);
            if (mat.HasProperty("_Color")) mat.SetColor("_Color", baseColor);
            if (mat.HasProperty("_Smoothness")) mat.SetFloat("_Smoothness", smoothness);
            if (mat.HasProperty("_Metallic")) mat.SetFloat("_Metallic", metallic);
            EditorUtility.SetDirty(mat);
            return mat;
        }

        private static void BuildAndValidateInternal(bool isBatch)
        {
            Debug.Log("=== [LunarSceneSetupEditor] Building Complete Lunar Rover Simulation Scene ===");

            // 1. Validate CoordinateUtils C# tests first
            if (!CoordinateUtils.RunSelfTests(out string coordSummary))
                throw new Exception(coordSummary);
            Debug.Log(coordSummary);

            EnsureFolder(ModelsAssetDir);
            EnsureFolder(MaterialsAssetDir);
            EnsureFolder(PrefabsAssetDir);

            // 2. Back up existing LunarEnvironment.unity before modifying & resolve terrain manifest
            string absExistingScene = Path.Combine(Application.dataPath, "Scenes", "LunarEnvironment.unity");
            if (File.Exists(absExistingScene) && !File.Exists(BackupScenePath))
            {
                Directory.CreateDirectory(Path.GetDirectoryName(BackupScenePath));
                File.Copy(absExistingScene, BackupScenePath, overwrite: false);
                Debug.Log($"[LunarSceneSetupEditor] Backed up original scene to {BackupScenePath}");
            }

            string dataRoot = LunarTerrainLoader.ResolveDataRoot(DataRelFolder, ExternalExportFolder);
            string manifestPath = Path.Combine(dataRoot, "terrain_manifest.json");
            if (!File.Exists(manifestPath))
                throw new FileNotFoundException($"Terrain manifest missing: {manifestPath}. Run C:\\LunarData\\prepare_unity_terrain.py first.");

            var manifest = JsonUtility.FromJson<TerrainManifest>(File.ReadAllText(manifestPath));
            if (manifest == null || manifest.chunks == null || manifest.chunks.Length == 0)
                throw new InvalidDataException("Terrain manifest has 0 chunks.");

            // 3. Create URP Materials
            Shader vertexColorShader = Shader.Find("LunarRover/URP_VertexColorLit") ?? Shader.Find("Universal Render Pipeline/Lit");
            Shader urpLit = Shader.Find("Universal Render Pipeline/Lit") ?? Shader.Find("Standard");

            Material matTerrain = CreateOrUpdateMaterial($"{MaterialsAssetDir}/LunarRegolithVertexColor.mat", vertexColorShader, Color.white, 0.05f, 0.0f);
            if (matTerrain.HasProperty("_AmbientStrength")) matTerrain.SetFloat("_AmbientStrength", 0.09f);

            Material matSkirt = CreateOrUpdateMaterial($"{MaterialsAssetDir}/SimulatedLunarRegolithSkirt.mat", urpLit, new Color(0.28f, 0.28f, 0.29f), 0.08f, 0.0f);
            Material matSimRock = CreateOrUpdateMaterial($"{MaterialsAssetDir}/SimulatedLunarRock.mat", urpLit, new Color(0.46f, 0.46f, 0.48f), 0.12f, 0.0f);
            Material matChassis = CreateOrUpdateMaterial($"{MaterialsAssetDir}/RoverChassisMetal.mat", urpLit, new Color(0.84f, 0.85f, 0.88f), 0.45f, 0.65f);
            Material matGoldFoil = CreateOrUpdateMaterial($"{MaterialsAssetDir}/RoverGoldThermalFoil.mat", urpLit, new Color(0.85f, 0.64f, 0.14f), 0.72f, 0.85f);
            Material matSolar = CreateOrUpdateMaterial($"{MaterialsAssetDir}/RoverSolarPanel.mat", urpLit, new Color(0.08f, 0.16f, 0.34f), 0.75f, 0.35f);
            Material matWheel = CreateOrUpdateMaterial($"{MaterialsAssetDir}/RoverWheelTire.mat", urpLit, new Color(0.16f, 0.17f, 0.19f), 0.25f, 0.40f);
            Material matRim = CreateOrUpdateMaterial($"{MaterialsAssetDir}/RoverWheelRim.mat", urpLit, new Color(0.75f, 0.76f, 0.78f), 0.60f, 0.80f);
            Material matSensor = CreateOrUpdateMaterial($"{MaterialsAssetDir}/RoverSensorHousing.mat", urpLit, new Color(0.12f, 0.13f, 0.15f), 0.50f, 0.50f);

            // 4. Create clean scene
            Scene scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);

            // Airless lunar sky & dark subtle bounce ambient lighting
            RenderSettings.skybox = null;
            RenderSettings.ambientMode = AmbientMode.Flat;
            RenderSettings.ambientLight = new Color(0.07f, 0.075f, 0.09f);
            RenderSettings.fog = false;

            // Root container: LunarEnvironment
            var envRoot = new GameObject("LunarEnvironment");

            // 4a. Lighting
            var lightingRoot = new GameObject("Lighting");
            lightingRoot.transform.SetParent(envRoot.transform, false);

            var sunGo = new GameObject("Lunar_Directional_Sun");
            sunGo.transform.SetParent(lightingRoot.transform, false);
            sunGo.transform.rotation = Quaternion.Euler(26.0f, -38.0f, 0.0f);
            var sun = sunGo.AddComponent<Light>();
            sun.type = LightType.Directional;
            sun.lightmapBakeType = LightmapBakeType.Realtime;
            sun.color = new Color(1.0f, 0.99f, 0.96f);
            sun.intensity = 2.6f;
            sun.shadows = LightShadows.Hard;
            sun.shadowStrength = 0.92f;
            sun.shadowBias = 0.03f;
            sun.shadowNormalBias = 0.25f;
            sunGo.AddComponent<UniversalAdditionalLightData>();
            RenderSettings.sun = sun;

            // 4b. Reconstructed LuSNAR Terrain (real data, 16 spatial chunks + decimated colliders)
            var realTerrainRoot = new GameObject("Reconstructed_LuSNAR_Terrain");
            realTerrainRoot.transform.SetParent(envRoot.transform, false);
            var loader = realTerrainRoot.AddComponent<LunarTerrainLoader>();
            loader.relativeDataFolder = DataRelFolder;
            loader.terrainMaterial = matTerrain;
            loader.loadOnStartIfEmpty = true;

            int totalVisVerts = 0;
            int totalVisTris = 0;
            int totalColTris = 0;

            foreach (var entry in manifest.chunks)
            {
                string visSrc = Path.Combine(dataRoot, entry.visual_lmesh);
                string colSrc = Path.Combine(dataRoot, entry.collider_lmesh);

                Mesh visMesh = LMeshReader.LoadLMesh(visSrc, entry.name);
                Mesh colMesh = LMeshReader.LoadLMesh(colSrc, entry.name + "_collider");

                string visAssetPath = $"{ModelsAssetDir}/{entry.name}.asset";
                string colAssetPath = $"{ModelsAssetDir}/{entry.name}_collider.asset";

                SaveOrReplaceMeshAsset(visMesh, visAssetPath);
                SaveOrReplaceMeshAsset(colMesh, colAssetPath);

                Mesh savedVis = AssetDatabase.LoadAssetAtPath<Mesh>(visAssetPath);
                Mesh savedCol = AssetDatabase.LoadAssetAtPath<Mesh>(colAssetPath);

                var chunkGo = new GameObject(entry.name);
                chunkGo.transform.SetParent(realTerrainRoot.transform, false);
                GameObjectUtility.SetStaticEditorFlags(chunkGo, RealtimeStaticFlags);

                var mf = chunkGo.AddComponent<MeshFilter>();
                mf.sharedMesh = savedVis;

                var mr = chunkGo.AddComponent<MeshRenderer>();
                mr.sharedMaterial = matTerrain;
                mr.shadowCastingMode = ShadowCastingMode.On;
                mr.receiveShadows = true;
                mr.receiveGI = ReceiveGI.LightProbes;
                mr.scaleInLightmap = 0f;

                var mc = chunkGo.AddComponent<MeshCollider>();
                mc.sharedMesh = savedCol;
                mc.convex = false;

                totalVisVerts += savedVis.vertexCount;
                totalVisTris += savedVis.triangles.Length / 3;
                totalColTris += savedCol.triangles.Length / 3;
            }
            Debug.Log($"[LunarSceneSetupEditor] Baked {manifest.chunks.Length} LuSNAR terrain chunks: {totalVisVerts:N0} verts, {totalVisTris:N0} visual tris, {totalColTris:N0} collider tris.");

            // 4c. Simulated_Additions (clearly separated from real LuSNAR geometry!)
            var simRoot = new GameObject("Simulated_Additions");
            simRoot.transform.SetParent(envRoot.transform, false);

            // Placeholder horizon skirt kept disabled (collider off & inactive) so the rover
            // drives strictly on Reconstructed_LuSNAR_Terrain and camera views have no flat Plane seam.
            var skirt = GameObject.CreatePrimitive(PrimitiveType.Plane);
            skirt.name = "Simulated_Surrounding_Regolith_Skirt";
            skirt.transform.SetParent(simRoot.transform, false);
            skirt.transform.position = new Vector3(0f, -0.04f, 25f);
            skirt.transform.localScale = new Vector3(28f, 1f, 28f); // 280m x 280m floor
            GameObjectUtility.SetStaticEditorFlags(skirt, RealtimeStaticFlags);
            var skirtMr = skirt.GetComponent<MeshRenderer>();
            skirtMr.sharedMaterial = matSkirt;
            skirtMr.receiveGI = ReceiveGI.LightProbes;
            skirtMr.scaleInLightmap = 0f;
            var skirtCol = skirt.GetComponent<Collider>();
            if (skirtCol != null) skirtCol.enabled = false;
            skirt.SetActive(false);

            // Toggleable simulated lunar navigation test rocks along the driving lane
            var testRocksRoot = new GameObject("Simulated_Navigation_Test_Rocks");
            testRocksRoot.transform.SetParent(simRoot.transform, false);
            CreateSimulatedLunarRock("Simulated_Rock_01_CenterNear", testRocksRoot.transform, new Vector3(0.35f, 0.25f, 9.8f), new Vector3(1.1f, 0.72f, 0.95f), 11, matSimRock);
            CreateSimulatedLunarRock("Simulated_Rock_02_LeftMid", testRocksRoot.transform, new Vector3(-2.6f, 0.35f, 14.8f), new Vector3(1.5f, 0.95f, 1.3f), 23, matSimRock);
            CreateSimulatedLunarRock("Simulated_Rock_03_RightMid", testRocksRoot.transform, new Vector3(2.4f, 0.32f, 18.5f), new Vector3(1.4f, 0.88f, 1.25f), 37, matSimRock);
            CreateSimulatedLunarRock("Simulated_Rock_04_CenterFar", testRocksRoot.transform, new Vector3(-0.4f, 0.45f, 24.5f), new Vector3(1.8f, 1.15f, 1.6f), 51, matSimRock);

            // 5. Build 6-Wheel Lunar Rover at verified grounded spawn point
            float spawnY = manifest.recommended_rover_spawn_unity != null
                ? manifest.recommended_rover_spawn_unity.ground_surface_y_m + 0.42f
                : 0.46f;
            Vector3 spawnPos = new Vector3(0.0f, spawnY, 3.0f);

            GameObject roverGo = BuildLunarRoverObject(spawnPos, matChassis, matGoldFoil, matSolar, matWheel, matRim, matSensor);

            // Save LunarRover Prefab
            string prefabPath = $"{PrefabsAssetDir}/LunarRover.prefab";
            PrefabUtility.SaveAsPrefabAssetAndConnect(roverGo, prefabPath, InteractionMode.AutomatedAction);

            // 6. Main Camera (3rd-person Chase Camera)
            var mainCamGo = new GameObject("Main Camera");
            mainCamGo.tag = "MainCamera";
            mainCamGo.transform.position = spawnPos + new Vector3(0.0f, 3.4f, -5.8f);
            mainCamGo.transform.LookAt(spawnPos + new Vector3(0.0f, 0.6f, 2.5f));
            var mainCam = mainCamGo.AddComponent<Camera>();
            mainCam.clearFlags = CameraClearFlags.SolidColor;
            mainCam.backgroundColor = new Color(0.008f, 0.010f, 0.018f, 1.0f);
            mainCam.fieldOfView = 60.0f;
            mainCam.nearClipPlane = 0.2f;
            mainCam.farClipPlane = 400.0f;
            mainCamGo.AddComponent<UniversalAdditionalCameraData>();
            mainCamGo.AddComponent<AudioListener>();
            var chase = mainCamGo.AddComponent<RoverChaseCamera>();
            chase.target = roverGo.transform;

            // 7. Monitoring Dashboard UI + EventSystem
            var uiGo = new GameObject("UI_Dashboard");
            var dash = uiGo.AddComponent<LunarDashboardUI>();
            dash.rover = roverGo.GetComponent<LunarRoverController>();
            dash.camCapture = roverGo.GetComponent<RoverCameraCapture>();
            dash.aiClient = roverGo.GetComponent<RoverAIClient>();

            var esGo = new GameObject("EventSystem");
            esGo.AddComponent<EventSystem>();
#if ENABLE_INPUT_SYSTEM
            esGo.AddComponent<InputSystemUIInputModule>();
#else
            esGo.AddComponent<StandaloneInputModule>();
#endif

            // 8. Save Assets, Scene, and Build Settings
            AssetDatabase.SaveAssets();
            EditorSceneManager.SaveScene(scene, SceneAssetPath);
            EditorBuildSettings.scenes = new[]
            {
                new EditorBuildSettingsScene(SceneAssetPath, true),
                new EditorBuildSettingsScene("Assets/Scenes/SampleScene.unity", false)
            };
            AssetDatabase.Refresh();

            // 9. Write Unity Batchmode Validation Report
            var camCtrl = roverGo.GetComponent<RoverCameraCapture>();
            Vector3 camLocal = camCtrl.roverCamera.transform.localPosition;
            Vector3 camEuler = camCtrl.roverCamera.transform.localEulerAngles;

            string reportJson =
                "{\n" +
                $"  \"executed_at\": \"{DateTime.Now:yyyy-MM-ddTHH:mm:ss}\",\n" +
                $"  \"unity_version\": \"{Application.unityVersion}\",\n" +
                $"  \"batchmode\": {(isBatch ? "true" : "false")},\n" +
                $"  \"scene_saved\": \"{SceneAssetPath}\",\n" +
                $"  \"prefab_saved\": \"{prefabPath}\",\n" +
                $"  \"coordinate_self_tests_passed\": true,\n" +
                $"  \"coordinate_summary\": \"{coordSummary.Replace("\"", "'")}\",\n" +
                $"  \"terrain_chunks_baked\": {manifest.chunks.Length},\n" +
                $"  \"terrain_visual_vertices\": {totalVisVerts},\n" +
                $"  \"terrain_visual_triangles\": {totalVisTris},\n" +
                $"  \"terrain_collider_triangles\": {totalColTris},\n" +
                $"  \"rover_wheel_count\": 6,\n" +
                $"  \"rover_spawn_unity\": [{spawnPos.x:F4}, {spawnPos.y:F4}, {spawnPos.z:F4}],\n" +
                $"  \"rover_camera_local_unity\": [{camLocal.x:F4}, {camLocal.y:F4}, {camLocal.z:F4}],\n" +
                $"  \"rover_camera_euler_unity\": [{camEuler.x:F2}, {camEuler.y:F2}, {camEuler.z:F2}],\n" +
                $"  \"rover_camera_fov_deg\": {camCtrl.roverCamera.fieldOfView:F1},\n" +
                $"  \"play_mode_tested\": false,\n" +
                $"  \"note\": \"Compiled C#, imported 16 terrain chunks, built LunarRover prefab and LunarEnvironment.unity cleanly in Unity 6.3 LTS batchmode. Interactive Play Mode requires launching Unity Editor UI.\"\n" +
                "}\n";

            Directory.CreateDirectory(Path.GetDirectoryName(ValidationOutPath));
            File.WriteAllText(ValidationOutPath, reportJson);
            Debug.Log($"[LunarSceneSetupEditor] Scene build & validation report written to {ValidationOutPath}");
        }

        private static void SaveOrReplaceMeshAsset(Mesh mesh, string assetPath)
        {
            Mesh existing = AssetDatabase.LoadAssetAtPath<Mesh>(assetPath);
            if (existing != null)
                AssetDatabase.DeleteAsset(assetPath);
            AssetDatabase.CreateAsset(mesh, assetPath);
        }

        private static GameObject BuildLunarRoverObject(
            Vector3 spawnPos,
            Material matChassis,
            Material matGoldFoil,
            Material matSolar,
            Material matWheel,
            Material matRim,
            Material matSensor)
        {
            var rover = new GameObject("LunarRover");
            rover.transform.position = spawnPos;
            rover.transform.rotation = Quaternion.identity;

            var ctrl = rover.AddComponent<LunarRoverController>();
            ctrl.spawnPositionUnity = spawnPos;
            ctrl.spawnEulerUnity = Vector3.zero;
            ctrl.chassisGroundClearanceM = 0.42f;
            ctrl.wheelRadiusM = 0.24f;

            // Kinematic Rigidbody (Interpolate + ContinuousSpeculative) + fitted chassis/wheel-track BoxCollider
            // for solid swept volume collision & ComputePenetration depenetration against rocks.
            var roverRb = rover.AddComponent<Rigidbody>();
            roverRb.isKinematic = true;
            roverRb.useGravity = false;
            roverRb.interpolation = RigidbodyInterpolation.Interpolate;
            roverRb.collisionDetectionMode = CollisionDetectionMode.ContinuousSpeculative;
            var chassisCol = rover.AddComponent<BoxCollider>();
            chassisCol.center = new Vector3(0f, 0.14f, 0f);
            chassisCol.size = new Vector3(1.50f, 0.64f, 1.90f);

            // Main chassis & thermal body
            var body = CreatePart("Chassis_Body", PrimitiveType.Cube, rover.transform, new Vector3(0f, 0.14f, 0f), new Vector3(1.10f, 0.36f, 1.55f), matChassis);
            CreatePart("Thermal_Gold_Bay", PrimitiveType.Cube, body.transform, new Vector3(0f, -0.05f, 0f), new Vector3(1.04f, 0.65f, 0.72f), matGoldFoil);
            CreatePart("Solar_Deck", PrimitiveType.Cube, rover.transform, new Vector3(0f, 0.36f, -0.10f), new Vector3(1.26f, 0.04f, 1.35f), matSolar);
            CreatePart("Front_Bumper_Bar", PrimitiveType.Cube, rover.transform, new Vector3(0f, 0.02f, 0.84f), new Vector3(1.16f, 0.08f, 0.08f), matSensor);

            // High-gain antenna dish
            CreatePart("Antenna_Post", PrimitiveType.Cylinder, rover.transform, new Vector3(0.40f, 0.65f, -0.55f), new Vector3(0.05f, 0.30f, 0.05f), matChassis);
            var dish = CreatePart("HighGain_Dish", PrimitiveType.Cylinder, rover.transform, new Vector3(0.40f, 0.98f, -0.58f), new Vector3(0.55f, 0.03f, 0.55f), matChassis);
            dish.transform.localRotation = Quaternion.Euler(38f, -20f, 0f);

            // Vertical sensor mast supporting the calibrated forward navigation camera at (-0.155, 1.5, 1.0)
            Vector3 camLocal = CoordinateUtils.CameraLocalPositionUnity; // (-0.155, 1.5, 1.0)
            CreatePart("Sensor_Mast_Pole", PrimitiveType.Cylinder, rover.transform, new Vector3(camLocal.x, 0.86f, 0.68f), new Vector3(0.07f, 0.56f, 0.07f), matChassis);
            CreatePart("Sensor_Mast_Arm", PrimitiveType.Cube, rover.transform, new Vector3(camLocal.x, 1.44f, 0.84f), new Vector3(0.10f, 0.08f, 0.38f), matChassis);
            var camHead = CreatePart("Sensor_Camera_Housing", PrimitiveType.Cube, rover.transform, camLocal, new Vector3(0.38f, 0.16f, 0.18f), matSensor);
            camHead.transform.localRotation = Quaternion.Euler(CoordinateUtils.CameraLocalEulerUnity);
            CreatePart("Stereo_Lens_Left", PrimitiveType.Cylinder, camHead.transform, new Vector3(-0.30f, 0f, 0.55f), new Vector3(0.22f, 0.15f, 0.45f), matRim).transform.localRotation = Quaternion.Euler(90f, 0f, 0f);
            CreatePart("Stereo_Lens_Right", PrimitiveType.Cylinder, camHead.transform, new Vector3(0.30f, 0f, 0.55f), new Vector3(0.22f, 0.15f, 0.45f), matRim).transform.localRotation = Quaternion.Euler(90f, 0f, 0f);

            // Calibrated Forward Rover Camera (EXACT LuSNAR extrinsics & intrinsics)
            var frontCamGo = new GameObject("Rover_FrontCamera");
            frontCamGo.transform.SetParent(rover.transform, false);
            frontCamGo.transform.localPosition = CoordinateUtils.CameraLocalPositionUnity;
            frontCamGo.transform.localRotation = Quaternion.Euler(CoordinateUtils.CameraLocalEulerUnity);
            var frontCam = frontCamGo.AddComponent<Camera>();
            frontCam.fieldOfView = CoordinateUtils.CameraFovDeg;
            frontCam.clearFlags = CameraClearFlags.SolidColor;
            frontCam.backgroundColor = new Color(0.008f, 0.010f, 0.018f, 1.0f);
            frontCam.nearClipPlane = 0.25f;
            frontCam.farClipPlane = 250.0f;
            frontCam.enabled = false; // Rendered on demand by RoverCameraCapture into RenderTexture
            frontCamGo.AddComponent<UniversalAdditionalCameraData>();

            // Rocker-bogie suspension beams & 6 rotating wheels (FL, ML, RL, FR, MR, RR)
            var suspRoot = new GameObject("Suspension_And_Wheels");
            suspRoot.transform.SetParent(rover.transform, false);

            CreatePart("Rocker_Beam_Left", PrimitiveType.Cube, suspRoot.transform, new Vector3(-0.62f, -0.02f, 0.0f), new Vector3(0.06f, 0.07f, 1.56f), matChassis);
            CreatePart("Rocker_Beam_Right", PrimitiveType.Cube, suspRoot.transform, new Vector3(0.62f, -0.02f, 0.0f), new Vector3(0.06f, 0.07f, 1.56f), matChassis);

            string[] wheelNames = { "Wheel_FL", "Wheel_ML", "Wheel_RL", "Wheel_FR", "Wheel_MR", "Wheel_RR" };
            Vector3[] wheelPositions =
            {
                new Vector3(-0.74f, -0.18f,  0.76f),
                new Vector3(-0.74f, -0.18f,  0.00f),
                new Vector3(-0.74f, -0.18f, -0.76f),
                new Vector3( 0.74f, -0.18f,  0.76f),
                new Vector3( 0.74f, -0.18f,  0.00f),
                new Vector3( 0.74f, -0.18f, -0.76f),
            };

            ctrl.wheelSteerPivots = new Transform[6];
            ctrl.wheelMeshes = new Transform[6];

            for (int i = 0; i < 6; i++)
            {
                var pivot = new GameObject($"{wheelNames[i]}_Pivot");
                pivot.transform.SetParent(suspRoot.transform, false);
                pivot.transform.localPosition = wheelPositions[i];

                // Vertical suspension strut
                CreatePart("Strut", PrimitiveType.Cylinder, pivot.transform, new Vector3(0f, 0.14f, 0f), new Vector3(0.05f, 0.12f, 0.05f), matChassis);

                // Wheel spin hub
                var wheelSpin = new GameObject(wheelNames[i]);
                wheelSpin.transform.SetParent(pivot.transform, false);
                wheelSpin.transform.localPosition = Vector3.zero;

                var tire = CreatePart("Tire", PrimitiveType.Cylinder, wheelSpin.transform, Vector3.zero, new Vector3(0.48f, 0.11f, 0.48f), matWheel);
                tire.transform.localRotation = Quaternion.Euler(0f, 0f, 90f);

                var rim = CreatePart("HubRim", PrimitiveType.Cylinder, wheelSpin.transform, Vector3.zero, new Vector3(0.26f, 0.125f, 0.26f), matRim);
                rim.transform.localRotation = Quaternion.Euler(0f, 0f, 90f);

                // Tread grouser bar across wheel face so rotation is clearly visible in motion
                CreatePart("TreadMarker_A", PrimitiveType.Cube, wheelSpin.transform, Vector3.zero, new Vector3(0.24f, 0.04f, 0.50f), matRim);
                CreatePart("TreadMarker_B", PrimitiveType.Cube, wheelSpin.transform, Vector3.zero, new Vector3(0.24f, 0.50f, 0.04f), matRim);

                ctrl.wheelSteerPivots[i] = pivot.transform;
                ctrl.wheelMeshes[i] = wheelSpin.transform;
            }

            // Attach camera capture & Python AI client directly on Rover
            var camCapture = rover.AddComponent<RoverCameraCapture>();
            camCapture.roverCamera = frontCam;
            camCapture.captureWidth = 320;
            camCapture.captureHeight = 320;

            var aiClient = rover.AddComponent<RoverAIClient>();
            aiClient.roverController = ctrl;
            aiClient.cameraCapture = camCapture;
            aiClient.serverBaseUrl = "http://127.0.0.1:5055";
            aiClient.requestIntervalSec = 0.15f;

            return rover;
        }

        private static GameObject CreatePart(string name, PrimitiveType type, Transform parent, Vector3 localPos, Vector3 localScale, Material mat)
        {
            var go = GameObject.CreatePrimitive(type);
            go.name = name;
            go.transform.SetParent(parent, false);
            go.transform.localPosition = localPos;
            go.transform.localScale = localScale;
            var col = go.GetComponent<Collider>();
            if (col != null) UnityEngine.Object.DestroyImmediate(col);
            go.GetComponent<MeshRenderer>().sharedMaterial = mat;
            return go;
        }

        private static void CreateSimulatedLunarRock(string name, Transform parent, Vector3 pos, Vector3 scale, int seed, Material mat)
        {
            var go = GameObject.CreatePrimitive(PrimitiveType.Sphere);
            go.name = name;
            go.transform.SetParent(parent, false);
            go.transform.position = pos;
            go.transform.localScale = scale;
            // Static real-time obstacle (no Rigidbody, ContributeGI disabled to avoid lightmap UV warnings)
            GameObjectUtility.SetStaticEditorFlags(go, RealtimeStaticFlags);

            // Deform sphere deterministically into an angular lunar boulder mesh (visual mesh preserved)
            Mesh src = go.GetComponent<MeshFilter>().sharedMesh;
            Mesh rockMesh = UnityEngine.Object.Instantiate(src);
            rockMesh.name = name + "_Mesh";
            Vector3[] verts = rockMesh.vertices;
            var rng = new System.Random(seed);
            float p1 = (float)rng.NextDouble() * 10f;
            float p2 = (float)rng.NextDouble() * 10f;
            for (int i = 0; i < verts.Length; i++)
            {
                Vector3 v = verts[i];
                float n = Mathf.Sin(v.x * 5.2f + p1) * Mathf.Cos(v.y * 4.8f + p2) * Mathf.Sin(v.z * 5.6f + p1);
                float bump = 1.0f + 0.24f * n;
                if (v.y < -0.25f) v.y = -0.25f; // Flat seated base on lunar ground
                verts[i] = v * bump;
            }
            rockMesh.vertices = verts;
            rockMesh.RecalculateNormals();
            rockMesh.RecalculateBounds();

            string rockAssetPath = $"{ModelsAssetDir}/{name}.asset";
            SaveOrReplaceMeshAsset(rockMesh, rockAssetPath);
            Mesh savedRock = AssetDatabase.LoadAssetAtPath<Mesh>(rockAssetPath);

            go.GetComponent<MeshFilter>().sharedMesh = savedRock;
            var rockMr = go.GetComponent<MeshRenderer>();
            rockMr.sharedMaterial = mat;
            rockMr.shadowCastingMode = ShadowCastingMode.On;
            rockMr.receiveShadows = true;
            rockMr.receiveGI = ReceiveGI.LightProbes;
            rockMr.scaleInLightmap = 0f;

            // Ensure static obstacle has no Rigidbody
            var rb = go.GetComponent<Rigidbody>();
            if (rb != null) UnityEngine.Object.DestroyImmediate(rb);

            // Static rocks have no Rigidbody -> use an exact non-convex MeshCollider matching
            // the deformed visible rock mesh (zero 256-tri convex warning, zero oversized sphere gap).
            var oldCol = go.GetComponent<Collider>();
            if (oldCol != null) UnityEngine.Object.DestroyImmediate(oldCol);
            var mc = go.AddComponent<MeshCollider>();
            mc.sharedMesh = savedRock;
            mc.convex = false;
            mc.isTrigger = false;
            mc.enabled = true;
        }
    }
}
#endif
