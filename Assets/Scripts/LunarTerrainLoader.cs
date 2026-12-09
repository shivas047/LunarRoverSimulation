using System;
using System.IO;
using UnityEngine;
using UnityEngine.Rendering;

namespace LunarRoverSim
{
    [Serializable]
    public class TerrainChunkEntry
    {
        public string name;
        public string visual_lmesh;
        public string collider_lmesh;
        public int visual_vertices;
        public int visual_triangles;
        public int collider_vertices;
        public int collider_triangles;
        public bool contains_labeled_rocks;
        public float[] bounds_unity_min;
        public float[] bounds_unity_max;
    }

    [Serializable]
    public class TerrainSpawnInfo
    {
        public float[] position_m;
        public float ground_surface_y_m;
    }

    [Serializable]
    public class TerrainManifest
    {
        public string generated;
        public string source_mesh;
        public TerrainSpawnInfo recommended_rover_spawn_unity;
        public TerrainChunkEntry[] chunks;
    }

    /// <summary>
    /// Fast, exact binary reader for Unity-frame .lmesh terrain chunks exported by
    /// C:\LunarData\prepare_unity_terrain.py. Preserves exact Rover->Unity coordinates,
    /// outward Unity normals, RGBA32 LuSNAR photographic vertex colours, and CW winding.
    /// </summary>
    public static class LMeshReader
    {
        public static Mesh LoadLMesh(string filePath, string meshName = "LunarChunk")
        {
            if (!File.Exists(filePath))
                throw new FileNotFoundException($"LMesh file not found: {filePath}");

            using var fs = new FileStream(filePath, FileMode.Open, FileAccess.Read);
            using var br = new BinaryReader(fs);

            byte[] magic = br.ReadBytes(4);
            if (magic.Length != 4 || magic[0] != 'L' || magic[1] != 'M' || magic[2] != 'E' || magic[3] != 'S')
                throw new InvalidDataException($"Invalid .lmesh magic header in {filePath}");

            uint version = br.ReadUInt32();
            if (version != 1)
                throw new InvalidDataException($"Unsupported .lmesh version {version} in {filePath}");

            int nVerts = (int)br.ReadUInt32();
            int nTris = (int)br.ReadUInt32();
            uint flags = br.ReadUInt32();
            bool hasNormals = (flags & 1u) != 0;
            bool hasColors = (flags & 2u) != 0;

            var verts = new Vector3[nVerts];
            byte[] vBytes = br.ReadBytes(nVerts * 12);
            for (int i = 0; i < nVerts; i++)
            {
                int o = i * 12;
                verts[i] = new Vector3(
                    BitConverter.ToSingle(vBytes, o),
                    BitConverter.ToSingle(vBytes, o + 4),
                    BitConverter.ToSingle(vBytes, o + 8));
            }

            Vector3[] normals = null;
            if (hasNormals)
            {
                normals = new Vector3[nVerts];
                byte[] nBytes = br.ReadBytes(nVerts * 12);
                for (int i = 0; i < nVerts; i++)
                {
                    int o = i * 12;
                    normals[i] = new Vector3(
                        BitConverter.ToSingle(nBytes, o),
                        BitConverter.ToSingle(nBytes, o + 4),
                        BitConverter.ToSingle(nBytes, o + 8));
                }
            }

            Color32[] colors = null;
            if (hasColors)
            {
                colors = new Color32[nVerts];
                byte[] cBytes = br.ReadBytes(nVerts * 4);
                for (int i = 0; i < nVerts; i++)
                {
                    int o = i * 4;
                    colors[i] = new Color32(cBytes[o], cBytes[o + 1], cBytes[o + 2], cBytes[o + 3]);
                }
            }

            int[] tris = new int[nTris * 3];
            byte[] tBytes = br.ReadBytes(nTris * 12);
            for (int i = 0; i < tris.Length; i++)
            {
                tris[i] = (int)BitConverter.ToUInt32(tBytes, i * 4);
            }

            var mesh = new Mesh
            {
                name = meshName,
                indexFormat = nVerts > 65000 ? IndexFormat.UInt32 : IndexFormat.UInt16
            };
            mesh.SetVertices(verts);
            if (normals != null) mesh.SetNormals(normals);
            if (colors != null) mesh.SetColors(colors);
            mesh.SetTriangles(tris, 0, true);
            if (normals == null) mesh.RecalculateNormals();
            mesh.RecalculateBounds();
            return mesh;
        }
    }

    /// <summary>
    /// Runtime fallback terrain loader if chunk GameObjects are not already pre-baked in the scene.
    /// </summary>
    public class LunarTerrainLoader : MonoBehaviour
    {
        [Tooltip("Relative path under Assets/ containing terrain_manifest.json and chunks/")]
        public string relativeDataFolder = "Data/LunarTerrain";
        [Tooltip("Fallback absolute path exported by C:\\LunarData\\prepare_unity_terrain.py")]
        public string externalExportFolder = @"C:\LunarData\UnityExport\LunarTerrain";
        public Material terrainMaterial;
        public bool loadOnStartIfEmpty = true;

        private void Start()
        {
            if (loadOnStartIfEmpty && transform.childCount == 0)
            {
                LoadAllChunksRuntime();
            }
        }

        public static string ResolveDataRoot(string relFolder, string extFolder)
        {
            string localDir = Path.Combine(Application.dataPath, relFolder);
            if (File.Exists(Path.Combine(localDir, "terrain_manifest.json")))
                return localDir;
            if (!string.IsNullOrEmpty(extFolder) && File.Exists(Path.Combine(extFolder, "terrain_manifest.json")))
                return extFolder;
            return localDir;
        }

        public void LoadAllChunksRuntime()
        {
            string baseDir = ResolveDataRoot(relativeDataFolder, externalExportFolder);
            string manifestPath = Path.Combine(baseDir, "terrain_manifest.json");
            if (!File.Exists(manifestPath))
            {
                Debug.LogError($"[LunarTerrainLoader] Manifest not found: {manifestPath}");
                return;
            }

            var manifest = JsonUtility.FromJson<TerrainManifest>(File.ReadAllText(manifestPath));
            if (terrainMaterial == null)
            {
                Shader sh = Shader.Find("LunarRover/URP_VertexColorLit") ?? Shader.Find("Universal Render Pipeline/Lit");
                terrainMaterial = new Material(sh) { name = "LunarRegolithVertexColorMat" };
            }

            int loaded = 0;
            foreach (var entry in manifest.chunks)
            {
                string visPath = Path.Combine(baseDir, entry.visual_lmesh);
                string colPath = Path.Combine(baseDir, entry.collider_lmesh);
                var go = new GameObject(entry.name);
                go.transform.SetParent(transform, false);

                var mf = go.AddComponent<MeshFilter>();
                mf.sharedMesh = LMeshReader.LoadLMesh(visPath, entry.name);

                var mr = go.AddComponent<MeshRenderer>();
                mr.sharedMaterial = terrainMaterial;

                var mc = go.AddComponent<MeshCollider>();
                mc.sharedMesh = LMeshReader.LoadLMesh(colPath, entry.name + "_collider");
                mc.convex = false;
                loaded++;
            }
            Debug.Log($"[LunarTerrainLoader] Loaded {loaded} reconstructed LuSNAR terrain chunks at runtime.");
        }
    }
}
