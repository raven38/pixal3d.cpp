// post-replay — re-run the post-neural stages (weld, hole fill, decimation, UV
// bake, GLB write) from a TRELLIS_DUMP_POST dump, skipping the ~10-minute
// neural pipeline. Development harness for iterating on mesh/texture
// post-processing.
//
//   post-replay <dump.bin> <out.glb> [--box-uv] [--faces N] [--atlas T]
//               [--decim GRID] [--no-weld] [--no-fill] [--no-remesh] [--no-bake]
//               [--band N] [--no-snap] [--decimated MESH.bin] [--min-part FRAC]
//   --min-part: drop parts below FRAC x the largest part's faces (default 0.02 after remesh,
//               0.03 after decimation; 0 keeps every part). Same flag as trellis-cli.
//   --decimated: decimate_qem を走らせず、既に間引いたメッシュ（i32 V,F; f32 verts; i32 faces、
//                trellis-test-decimate-bench の出力）を読んで weld/fill/drop → bake へ進む。
//                同じ dump から作った 2 つの間引き結果を、同じ bake で GLB にして比べるため。
#include "uv_bake.h"
#include "tri_bvh.h"
#include "remesh_dc.h"
#include "mesh_glb.h"
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using trellis::VoxelPbr;

static double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// boundary/non-manifold audit over the welded index space (positions assumed welded)
#include <unordered_map>
static void audit(const char* tag, const std::vector<int32_t>& faces) {
    std::unordered_map<uint64_t,int> e;
    e.reserve(faces.size() * 2);
    const size_t F = faces.size() / 3;
    auto k = [](int a, int b){ if (a>b){int t=a;a=b;b=t;} return ((uint64_t)(uint32_t)a<<32)|(uint32_t)b; };
    for (size_t f = 0; f < F; ++f)
        for (int j = 0; j < 3; ++j) e[k(faces[3*f+j], faces[3*f+(j+1)%3])]++;
    size_t nb = 0, nm = 0;
    for (auto& kv : e) { if (kv.second == 1) ++nb; else if (kv.second > 2) ++nm; }
    printf("  [audit] %-22s F=%-9zu boundary_edges=%-7zu nonmanifold=%zu\n", tag, F, nb, nm);
    fflush(stdout);
}

int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage: post-replay <dump.bin> <out.glb> [opts]\n"); return 1; }
    const char* dump = argv[1];
    const char* out = argv[2];
    bool boxuv = false, do_weld = true, do_fill = true, do_bake = true, do_remesh = true, do_snap = true;
    int band = 1;
    int faces_target = 300000, atlas = 2048, decim = -1;
    float min_part = -1.0f;   // --min-part FRAC (same meaning as trellis-cli's); -1 => 0.02 / 0.03
    const char* decimated = nullptr;
    for (int i = 3; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--box-uv") boxuv = true;
        else if (a == "--faces" && i+1 < argc) faces_target = atoi(argv[++i]);
        else if (a == "--atlas" && i+1 < argc) atlas = atoi(argv[++i]);
        else if (a == "--decim" && i+1 < argc) decim = atoi(argv[++i]);
        else if (a == "--no-weld") do_weld = false;
        else if (a == "--no-fill") do_fill = false;
        else if (a == "--no-bake") do_bake = false;
        else if (a == "--no-remesh") do_remesh = false;
        else if (a == "--band" && i+1 < argc) band = atoi(argv[++i]);
        else if (a == "--no-snap") do_snap = false;
        else if (a == "--decimated" && i+1 < argc) decimated = argv[++i];
        else if (a == "--min-part" && i+1 < argc) {
            const char* v = argv[++i]; char* end = nullptr;
            min_part = std::strtof(v, &end);
            if (!end || *end || !std::isfinite(min_part) || min_part < 0.0f || min_part >= 1.0f) {
                fprintf(stderr, "--min-part expects a fraction in [0, 1), got '%s'\n", v); return 1;
            }
        }
    }

    FILE* f = fopen(dump, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", dump); return 1; }
    int V, F, Mv, res;
    // Read the header in one call. The order in which the operands of '+' run is
    // unspecified: MSVC runs those four freads right to left, so on Windows V got res,
    // F got Mv and so on; the body reads then came up short and the tool exited 1 silently.
    int32_t hdr[4];
    if (fread(hdr,4,4,f) != 4) { fprintf(stderr, "%s: header is short\n", dump); return 1; }
    V = hdr[0]; F = hdr[1]; Mv = hdr[2]; res = hdr[3];
    std::vector<float> verts((size_t)V*3);
    std::vector<int32_t> faces((size_t)F*3);
    std::vector<std::array<int,3>> coords((size_t)Mv);
    std::vector<float> pbr6((size_t)Mv*6);
    bool ok = fread(verts.data(),4,verts.size(),f) == verts.size()
           && fread(faces.data(),4,faces.size(),f) == faces.size();
    for (auto& c : coords) ok = ok && fread(c.data(),4,3,f) == 3;
    ok = ok && fread(pbr6.data(),4,pbr6.size(),f) == pbr6.size();
    if (!ok) { fprintf(stderr, "%s ends early: its header says V=%d F=%d Mv=%d\n", dump, V, F, Mv); return 1; }
    fclose(f);
    printf("loaded: V=%d F=%d voxels=%d res=%d\n", V, F, Mv, res);

    double t = now();
    if (do_weld) trellis::weld_vertices(verts, faces, nullptr, 1.0f / ((float)res * 8.0f));
    printf("  [weld %.1fs]\n", now()-t); t = now();
    audit("weld", faces);
    if (do_fill) trellis::fill_small_holes(faces);
    printf("  [fill %.1fs]\n", now()-t); t = now();
    audit("fill_small_holes", faces);

    trellis::TriBvh bvh = trellis::TriBvh::build(verts.data(), (int64_t)verts.size()/3,
                                                 faces.data(), (int64_t)faces.size()/3);
    printf("  [bvh %.1fs]\n", now()-t); t = now();
    trellis::Mesh rm;
    if (do_remesh) {
        rm = trellis::remesh_narrow_band_dc(verts.data(), (int64_t)verts.size()/3,
                                            faces.data(), (int64_t)faces.size()/3, bvh, res, band);
        printf("  [remesh %.1fs]\n", now()-t); t = now();
        audit("remesh", rm.faces);
        // match the CLI: clean degenerates/unify winding, drop floater components
        if (rm.F() > 0) {
            trellis::clean_mesh(rm.V(), rm.faces);
            audit("clean_mesh", rm.faces);
            int ndrop = trellis::drop_small_components(rm.verts, rm.faces, min_part >= 0.0f ? min_part : 0.02f);
            printf("  [clean+drop %.1fs] dropped=%d\n", now()-t, ndrop); t = now();
            audit("drop_components", rm.faces);
        }
    }
    const std::vector<float>& sverts = rm.F() > 0 ? rm.verts : verts;
    const std::vector<int32_t>& sfaces = rm.F() > 0 ? rm.faces : faces;

    std::vector<float> dv, dp; std::vector<int32_t> df;
    if (decim > 0) trellis::decimate_cluster(sverts, (int)sverts.size()/3, sfaces, (int)sfaces.size()/3, {}, decim, dv, df, dp);
    else if (decim == 0) { dv = sverts; df = sfaces; }
    else {
        if (decimated) {
            FILE* fm = fopen(decimated, "rb");
            if (!fm) { fprintf(stderr, "cannot open %s\n", decimated); return 1; }
            int dV = 0, dF = 0;
            if (fread(&dV,4,1,fm) != 1 || fread(&dF,4,1,fm) != 1) return 1;
            dv.resize((size_t)dV*3); df.resize((size_t)dF*3);
            if (fread(dv.data(),4,dv.size(),fm) != dv.size()) return 1;
            if (fread(df.data(),4,df.size(),fm) != df.size()) return 1;
            fclose(fm);
            printf("  loaded decimated mesh %s: V=%d F=%d\n", decimated, dV, dF);
        } else {
            // match the CLI: faithful QEM port (not the old meshopt/FQMS decimate_simplify)
            trellis::decimate_qem(sverts, (int)sverts.size()/3, sfaces, (int)sfaces.size()/3, faces_target, dv, df);
        }
        audit("decimate_qem", df);
        trellis::weld_vertices(dv, df, nullptr, 1.0f / ((float)res * 8.0f));
        audit("weld2", df);
        trellis::fill_small_holes(df);
        audit("fill2", df);
        int ndrop2 = trellis::drop_small_components(dv, df, min_part >= 0.0f ? min_part : 0.03f);
        if (ndrop2) printf("  dropped %d more comps\n", ndrop2);
        audit("drop2", df);
    }
    printf("  [decimate %.1fs]\n", now()-t); t = now();
    if (!do_bake) { printf("(--no-bake) done\n"); return 0; }

    VoxelPbr vox{&coords, &pbr6, res, do_snap ? &bvh : nullptr};
    const std::vector<float> no_vp;
    trellis::BakedMesh bm = boxuv
        ? trellis::uv_box_project(dv, (int)dv.size()/3, df, (int)df.size()/3, no_vp, atlas, &vox)
        : trellis::uv_bake(dv, (int)dv.size()/3, df, (int)df.size()/3, no_vp, atlas, &vox);
    if (!boxuv && !bm.ok())
        bm = trellis::uv_chart_project(dv, (int)dv.size()/3, df, (int)df.size()/3, no_vp, atlas, &vox);
    printf("  [bake %.1fs]\n", now()-t);
    if (!bm.ok()) { fprintf(stderr, "bake failed\n"); return 1; }
    printf("  [audit] bake: faces in=%zu out=%zu (dropped %lld)\n",
           df.size()/3, bm.faces.size()/3, (long long)(df.size()/3) - (long long)(bm.faces.size()/3));
    trellis::write_glb_textured(out, bm.verts.data(), (int64_t)bm.verts.size()/3, bm.uv.data(),
                                bm.faces.data(), (int64_t)bm.faces.size()/3, bm.base.data(), bm.mr.data(), bm.T,
                                /*double_sided=*/rm.F() == 0);
    printf("wrote %s (atlas %d)\n", out, bm.T);
    return 0;
}
