"""독립 PyVista 장면의 구성, 좌표 및 위상·측지선 검증."""
import ast
import json
import os
import runpy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pyvista as pv

DIRECTORY = Path(__file__).resolve().parent


def check_quadric(number, namespace):
    if number not in ("4.5_3", "4.5_5", "4.5_6"):
        return
    meshes = namespace["surfaces"]
    if number == "4.5_3":
        a, b, c = (namespace[k] for k in "abc")
        assert len(meshes) == 2
        assert {np.sign(mesh.points[0, 0]) for mesh in meshes} == {-1, 1}
        for mesh in meshes:
            x, y, z = mesh.points.T
            assert np.allclose((x / a)**2 - (y / b)**2 - (z / c)**2, 1)
    elif number == "4.5_5":
        x, y, z = meshes[0].points.T
        assert np.allclose(z, (x / namespace["a"])**2 - (y / namespace["b"])**2)
    else:
        for mesh in meshes:
            x, y, z = mesh.points.T
            assert np.all(z != 0)
            assert np.allclose(x**2 + y**2, (namespace["SLOPE"] * z)**2)


def check_point_types(scene, number):
    # 원점에서 접평면이 수평이므로 위쪽 법선에 대한 주곡률은 헤세 행렬의 고윳값이다.
    expected = [(1, 1) if number == "4.20" else (-1, -1), (-1, 1), (0, 1)]
    assert len(scene.renderers) == len(expected)
    for index, (renderer, signs) in enumerate(zip(scene.renderers, expected), 1):
        meshes = [actor.mapper.dataset for actor in renderer.actors.values()
                  if isinstance(actor, pv.Actor) and actor.mapper is not None]
        surface = max((mesh for mesh in meshes if mesh is not None), key=lambda mesh: mesh.n_cells)
        x, y, z = surface.points.astype(float).T
        terms = np.column_stack([x**2, x*y, y**2, x, y, np.ones_like(x)])
        coeff, _, rank, _ = np.linalg.lstsq(terms, z, rcond=None)
        assert rank == 6 and np.allclose(terms @ coeff, z, atol=1e-6)
        assert np.allclose(coeff[3:], 0, atol=1e-6), "접점 또는 접평면이 다릅니다."
        a, b, c = coeff[:3]
        curvatures = np.linalg.eigvalsh([[2*a, b], [b, 2*c]])
        curvatures[np.abs(curvatures) < 1e-6] = 0
        assert np.array_equal(np.sign(curvatures), signs), (number, index, curvatures)


def check_torus():
    scene = runpy.run_path(str(DIRECTORY / "figure_4_13.py"))
    surface = scene["torus"]
    t = np.linspace(0, 2 * np.pi, 121)
    assert np.allclose(surface(0, t), surface(2 * np.pi, t))
    assert np.allclose(surface(t, 0), surface(t, 2 * np.pi))
    p, xu, xv = scene["tangent_frame"]()
    u, v = scene["upper_surface"](p[:2])
    h = 1e-6
    du = (surface(u + h, v) - surface(u - h, v)) / (2 * h)
    dv = (surface(u, v + h) - surface(u, v - h)) / (2 * h)
    normal = np.cross(du, dv)
    assert np.allclose(surface(u, v), p)
    assert np.linalg.norm(normal) > 1e-6 and np.linalg.norm(np.cross(xu, xv)) > 1e-6
    assert np.allclose([xu @ normal, xv @ normal], 0, atol=1e-7)


def check_pseudosphere(scene):
    surface = scene["pseudosphere"]
    geodesic = scene["pseudosphere_geodesic"]
    corners = np.array([[-0.68, 1.14], [0.68, 1.14], [0, 3.5]])
    curves = [geodesic(corners[j], corners[(j + 1) % 3], 1600) for j in range(3)]
    for j, (points, velocity) in enumerate(curves):
        assert np.allclose(points[0], surface(*corners[j]))
        assert np.allclose(points[-1], surface(*corners[(j + 1) % 3]))
        x, y, z = points.T
        u, v = np.arctan2(x, -y), 1 / np.hypot(x, y)
        assert np.allclose(points, surface(u, v))
        assert np.ptp(np.linalg.norm(velocity, axis=1)) < 1e-8
        # 일정한 속력의 측지선에서는 가속도의 접평면 성분이 0이다.
        dt = 1 / (len(points) - 1)
        acc = np.gradient(velocity, dt, axis=0, edge_order=2)
        xu = np.c_[np.cos(u), np.sin(u), np.zeros_like(z)]
        xv = np.c_[-np.sin(u), np.cos(u), np.sqrt(v**2 - 1)] / v[:, None]
        assert np.max(np.abs(np.sum(acc * xu, axis=1))) < 2e-5
        assert np.max(np.abs(np.sum(acc * xv, axis=1))) < 2e-5
    angles = scene["triangle_angles"](curves)
    assert np.all(angles > 0) and angles.sum() < np.pi
    return np.degrees(angles.sum())


def main():
    records = json.loads((DIRECTORY / "figure_catalog.json").read_text())
    genus = runpy.run_path(str(DIRECTORY / "figure_6_10.py"))
    geodesic = runpy.run_path(str(DIRECTORY / "figure_6_13.py"))
    handle_mesh = genus["handle_mesh"]
    saddle_geodesic = geodesic["saddle_geodesic"]
    triangle_angles = geodesic["triangle_angles"]
    expected = {f"{c}.{i}" for c, count in [(4, 28), (5, 15), (6, 13)]
                for i in range(1, count + 1)}
    expected.remove("4.5")
    expected.update(f"4.5_{i}" for i in range(1, 7))
    actual = {r["id"] for r in records}
    assert actual == expected and len(records) == len(expected), actual ^ expected
    assert {r["file"] for r in records} == {f.name for f in DIRECTORY.glob("figure_*.py")}
    check_torus()
    for r in records:
        source = DIRECTORY / r["file"]
        assert source.stem == r["module"] == "figure_" + r["id"].replace(".", "_")
        for node in ast.walk(ast.parse(source.read_text())):
            if isinstance(node, ast.ImportFrom):
                assert not node.level and not (node.module or "").startswith(("modules", "figure_"))
        if r["builder"] is None:
            with TemporaryDirectory() as tmp:
                image = Path(tmp) / "figure.png"
                with patch.dict(os.environ, PYVISTA_SCREENSHOT=str(image)):
                    namespace = runpy.run_path(str(source), run_name="__main__")
                assert image.stat().st_size > 0
                check_quadric(r["id"], namespace)
            continue
        scene = runpy.run_path(str(source))[r["builder"]](off_screen=True)
        try:
            if r["id"] in ("4.20", "5.10"):
                check_point_types(scene, r["id"])
            for renderer in scene.renderers:
                assert np.isfinite(renderer.bounds).all() and len(renderer.actors) > 0
        finally:
            scene.close()
    # 닫힌 genus 2 메시: 경계 모서리 없음, Euler 지표 -2.
    vertices, faces = handle_mesh(2)
    edges = np.sort(np.vstack([faces[:,[0,1]], faces[:,[1,2]], faces[:,[2,0]]]), axis=1)
    unique, counts = np.unique(edges, axis=0, return_counts=True)
    assert np.all(counts == 2)
    assert len(vertices)-len(unique)+len(faces) == -2
    # 메시의 연결성까지 확인한다.
    neighbors = [[] for _ in vertices]
    for i,j in unique:
        neighbors[i].append(j); neighbors[j].append(i)
    visited, queue = {0}, [0]
    while queue:
        for v in neighbors[queue.pop()]:
            if v not in visited: visited.add(v); queue.append(v)
    assert len(visited) == len(vertices)
    # 안장곡면의 측지선은 표면 위에 있고 가속도는 표면법선에 평행하다.
    corners = np.array([[-.8,-.4],[.8,-.4],[0,.7]])
    curves = [saddle_geodesic(corners[j], corners[(j+1)%3], samples=1600) for j in range(3)]
    for j,(points,velocity) in enumerate(curves):
        assert np.allclose(points[:,2], points[:,0]*points[:,1])
        assert np.allclose(points[0,:2], corners[j])
        assert np.allclose(points[-1,:2], corners[(j+1)%3])
        acceleration = np.gradient(velocity, 1/(len(points)-1), axis=0, edge_order=2)
        xu = np.c_[np.ones(len(points)), np.zeros(len(points)), points[:,1]]
        xv = np.c_[np.zeros(len(points)), np.ones(len(points)), points[:,0]]
        assert np.max(np.abs(np.sum(acceleration*xu,axis=1))) < 2e-5
        assert np.max(np.abs(np.sum(acceleration*xv,axis=1))) < 2e-5
        assert np.ptp(np.linalg.norm(velocity,axis=1)) < 1e-6
    angles = triangle_angles(curves)
    assert np.all(angles > 0) and angles.sum() < np.pi
    angle_sum = check_pseudosphere(geodesic)
    print(f"{len(records)}개 파일 검증 완료 · 종수 2 곡면 χ=-2 · 의구면 내각 합 {angle_sum:.6f}°")


if __name__ == "__main__":
    main()
