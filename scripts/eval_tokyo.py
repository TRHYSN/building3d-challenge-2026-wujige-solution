#!/usr/bin/env python3
"""Evaluate predicted wireframes against GT wireframes using Building3D-style metrics."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred_dir", type=str, required=True)
    parser.add_argument("--gt_dir", type=str, required=True)
    parser.add_argument("--list_file", type=str, required=True)
    parser.add_argument("--distance_thresh", type=float, default=1.0)
    parser.add_argument("--out_json", type=str, default="")
    return parser.parse_args()


def load_name_list(path: str) -> List[str]:
    return [line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def scan_wireframes(root: Path) -> Dict[str, Path]:
    return {path.stem: path for path in sorted(root.rglob("*.obj")) if path.is_file()}


def resolve_wireframe_path(root: Path, name: str, index: Dict[str, Path] | None = None) -> Path:
    direct = root / f"{name}.obj"
    if direct.exists():
        return direct
    if index is not None and name in index:
        return index[name]
    return direct


def load_wireframe_obj(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    vertices: List[List[float]] = []
    edges = set()
    if not path.exists():
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 2), dtype=np.int64)
    for raw_line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if parts[0] == "v":
            vertices.append([float(x) for x in parts[1:4]])
        elif parts[0] == "l" and len(parts) >= 3:
            a, b = sorted([int(parts[1]) - 1, int(parts[2]) - 1])
            if a != b:
                edges.add((a, b))
    vertices_np = np.asarray(vertices, dtype=np.float64) if vertices else np.zeros((0, 3), dtype=np.float64)
    edges_np = np.asarray(sorted(edges), dtype=np.int64) if edges else np.zeros((0, 2), dtype=np.int64)
    return vertices_np, edges_np


def edge_vertices(vertices: np.ndarray, edges: np.ndarray) -> np.ndarray:
    return np.zeros((0, 2, 3), dtype=np.float64) if len(edges) == 0 else vertices[edges]


def hausdorff_distance_line(p_line: np.ndarray, t_line: np.ndarray, sample_points: int = 20) -> np.ndarray:
    n, m = p_line.shape[0], t_line.shape[0]
    if n == 0 or m == 0:
        return np.zeros((n, m), dtype=np.float64)
    all_lines = np.concatenate((p_line, t_line), axis=0)
    weights = np.linspace(0, 1, sample_points).reshape(1, sample_points, 1)
    all_points = all_lines[:, 0, :][:, np.newaxis, :] + weights * (all_lines[:, 1, :][:, np.newaxis, :] - all_lines[:, 0, :][:, np.newaxis, :])
    distance_matrix = cdist(all_points[:n].reshape(-1, 3), all_points[n : n + m].reshape(-1, 3), "euclidean")
    distance_matrix = distance_matrix.reshape(n, sample_points, m, sample_points)
    distance_matrix = np.transpose(distance_matrix, axes=(0, 2, 1, 3))
    h_pt = distance_matrix.min(-1).max(-1, keepdims=True)
    h_tp = distance_matrix.min(-2).max(-1, keepdims=True)
    return np.concatenate((h_pt, h_tp), axis=-1).max(-1)


def graph_edit_distance(pd_vertices: np.ndarray, pd_edges: np.ndarray, gt_vertices: np.ndarray, gt_edges: np.ndarray, wed_v: float) -> float:
    wed_e = 0.0
    if len(pd_vertices) > 0 and len(gt_vertices) > 0:
        distances = cdist(pd_vertices, gt_vertices)
        wed_v += float(np.sum(np.min(distances, axis=1)))
        min_indices = np.argmin(distances, axis=1)
        pd_vertices = pd_vertices.copy()
        for i, index in enumerate(min_indices):
            pd_vertices[i] = gt_vertices[index]
        unique_pd_vertices = np.unique(pd_vertices, axis=0)
        renew_pd_edges = pd_edges.copy()
        for i, point in enumerate(unique_pd_vertices):
            v_idxs = np.where((pd_vertices == point).all(axis=1))[0]
            for v_idx in v_idxs:
                renew_pd_edges[pd_edges == v_idx] = i
        renew_pd_edges = np.unique(renew_pd_edges, axis=0) if len(renew_pd_edges) else renew_pd_edges
        gt_edges_copy = gt_edges.copy()
        for edge in renew_pd_edges:
            e1_index = np.where((gt_vertices == unique_pd_vertices[edge[0]]).all(axis=1))[0]
            e2_index = np.where((gt_vertices == unique_pd_vertices[edge[1]]).all(axis=1))[0]
            if len(e1_index) == 0 or len(e2_index) == 0:
                wed_e += float(np.linalg.norm(unique_pd_vertices[edge[0]] - unique_pd_vertices[edge[1]]))
                continue
            target = np.array(sorted([e1_index[0], e2_index[0]]))
            matched = np.where((gt_edges_copy == target).all(axis=1))[0]
            if len(matched):
                mask = np.any(gt_edges_copy != target, axis=1)
                gt_edges_copy = gt_edges_copy[mask]
            else:
                wed_e += float(np.linalg.norm(unique_pd_vertices[edge[0]] - unique_pd_vertices[edge[1]]))
    sum_distance = sum(float(np.linalg.norm(gt_vertices[edge[0]] - gt_vertices[edge[1]])) for edge in gt_edges)
    if sum_distance <= 0:
        return 1.0 if (len(pd_edges) or len(gt_edges)) else 0.0
    return float((wed_e + wed_v) / sum_distance)


def computer_edges(edges_vertices: np.ndarray, vertices: np.ndarray) -> np.ndarray:
    index = []
    for edge in edges_vertices:
        indices = []
        for point in edge:
            matching = np.where((vertices == point).all(axis=1))[0]
            indices.append(int(matching[0]) if len(matching) > 0 else -1)
        index.append(indices)
    return np.sort(np.asarray(index, dtype=np.int64), axis=-1) if index else np.zeros((0, 2), dtype=np.int64)


def remove_corners(corner_a: np.ndarray, corner_b: np.ndarray) -> np.ndarray:
    if len(corner_a) == 0:
        return np.zeros((0, 3), dtype=np.float64)
    if len(corner_b) == 0:
        return corner_a.copy()
    a_view = corner_a.view([("", corner_a.dtype)] * corner_a.shape[1])
    b_view = corner_b.view([("", corner_b.dtype)] * corner_b.shape[1])
    diff = np.setdiff1d(a_view, b_view)
    return diff.view(corner_a.dtype).reshape(-1, corner_a.shape[1]) if diff.size else np.zeros((0, corner_a.shape[1]), dtype=corner_a.dtype)


def safe_div(n: float, d: float) -> float:
    return float(n / d) if d else 0.0


class APCalculator:
    def __init__(self, distance_thresh: float = 1.0):
        self.distance_thresh = distance_thresh
        self.reset()

    def reset(self) -> None:
        self.batch_size = 0
        self.ap_dict = {"tp_corners": 0.0, "tp_fp_corners": 0.0, "tp_fn_corners": 0.0, "distance": 0.0, "tp_edges": 0.0, "wed": 0.0, "tp_fp_edges": 0.0, "tp_fn_edges": 0.0}

    def compute_one(self, predicted_vertices: np.ndarray, predicted_edges: np.ndarray, wf_vertices: np.ndarray, wf_edges: np.ndarray) -> None:
        self.batch_size += 1
        pred_edges_vertices = edge_vertices(predicted_vertices, predicted_edges)
        wf_edges_vertices = edge_vertices(wf_vertices, wf_edges)
        if len(predicted_edges) != 0 and len(wf_edges) != 0:
            edge_distance = hausdorff_distance_line(pred_edges_vertices, wf_edges_vertices)
            predict_indices, label_indices = linear_sum_assignment(edge_distance) if edge_distance.size else (np.array([], dtype=np.int64), np.array([], dtype=np.int64))
            edge_mask = edge_distance[predict_indices, label_indices] <= self.distance_thresh if edge_distance.size else np.array([], dtype=bool)
            pr_corners = pred_edges_vertices[predict_indices[edge_mask]] if len(predict_indices) else np.zeros((0, 2, 3), dtype=np.float64)
            gt_corners = wf_edges_vertices[label_indices[edge_mask]] if len(label_indices) else np.zeros((0, 2, 3), dtype=np.float64)
            unmatch_pr = remove_corners(predicted_vertices, np.unique(pr_corners.reshape(-1, 3), axis=0) if len(pr_corners) else np.zeros((0, 3), dtype=np.float64))
            unmatch_gt = remove_corners(wf_vertices, np.unique(gt_corners.reshape(-1, 3), axis=0) if len(gt_corners) else np.zeros((0, 3), dtype=np.float64))
            distances = 0.0
            extra_tp = 0
            if len(unmatch_pr) and len(unmatch_gt):
                dmat = cdist(unmatch_pr, unmatch_gt)
                up_i, ug_i = linear_sum_assignment(dmat)
                umask = dmat[up_i, ug_i] <= self.distance_thresh
                distances += float(np.sum(dmat[up_i[umask], ug_i[umask]]))
                extra_tp = int(np.sum(umask))
            tp_corners = int(len(np.unique(pr_corners.reshape(-1, 3), axis=0))) + extra_tp if len(pr_corners) else extra_tp
            tp_fp_corners = int(len(predicted_vertices))
            tp_fn_corners = int(len(wf_vertices))
            tp_edges = int(np.sum(edge_mask))
            tp_fp_edges = int(len(predicted_edges))
            tp_fn_edges = int(len(wf_edges))
            if len(pr_corners):
                pr_vertices = np.unique(pr_corners.reshape(-1, 3), axis=0)
                gt_vertices = np.unique(gt_corners.reshape(-1, 3), axis=0)
                if len(pr_vertices) and len(gt_vertices):
                    dmat2 = cdist(pr_vertices, gt_vertices)
                    distances += float(np.sum(np.min(dmat2, axis=1)))
                predicted_vertices_for_wed = np.unique(wf_edges_vertices.reshape(-1, 3), axis=0)
                submission_edges = computer_edges(wf_edges_vertices, predicted_vertices_for_wed) if len(predicted_vertices_for_wed) else np.zeros((0, 2), dtype=np.int64)
                wed = graph_edit_distance(predicted_vertices_for_wed, submission_edges.copy(), wf_vertices.copy(), wf_edges.copy(), distances)
            else:
                wed = 1.0
        else:
            distances = 0.0
            tp_edges = 0
            tp_fp_edges = int(len(predicted_edges))
            tp_fn_edges = int(len(wf_edges))
            tp_fp_corners = int(len(predicted_vertices))
            tp_fn_corners = int(len(wf_vertices))
            if len(predicted_vertices) and len(wf_vertices):
                dmat = cdist(predicted_vertices, wf_vertices)
                p_i, l_i = linear_sum_assignment(dmat)
                mask = dmat[p_i, l_i] <= self.distance_thresh
                distances = float(np.sum(dmat[p_i[mask], l_i[mask]]))
                tp_corners = int(np.sum(mask))
            else:
                tp_corners = 0
            wed = 1.0 if (len(predicted_vertices) or len(wf_vertices)) else 0.0
        self.ap_dict["tp_corners"] += tp_corners
        self.ap_dict["tp_fp_corners"] += tp_fp_corners
        self.ap_dict["tp_fn_corners"] += tp_fn_corners
        self.ap_dict["distance"] += distances
        self.ap_dict["tp_edges"] += tp_edges
        self.ap_dict["wed"] += wed
        self.ap_dict["tp_fp_edges"] += tp_fp_edges
        self.ap_dict["tp_fn_edges"] += tp_fn_edges

    def output_accuracy(self) -> Dict[str, float]:
        tp_corners = self.ap_dict["tp_corners"]
        tp_fp_corners = self.ap_dict["tp_fp_corners"]
        tp_fn_corners = self.ap_dict["tp_fn_corners"]
        tp_edges = self.ap_dict["tp_edges"]
        tp_fp_edges = self.ap_dict["tp_fp_edges"]
        tp_fn_edges = self.ap_dict["tp_fn_edges"]
        cp = safe_div(tp_corners, tp_fp_corners)
        cr = safe_div(tp_corners, tp_fn_corners)
        ep = safe_div(tp_edges, tp_fp_edges)
        er = safe_div(tp_edges, tp_fn_edges)
        return {
            "WED": safe_div(self.ap_dict["wed"], self.batch_size),
            "ACO": safe_div(self.ap_dict["distance"], tp_corners) if tp_corners > 0 else float("nan"),
            "CP": cp,
            "CR": cr,
            "CF1": safe_div(2 * cp * cr, cp + cr) if (cp + cr) > 0 else 0.0,
            "EP": ep,
            "ER": er,
            "EF1": safe_div(2 * ep * er, ep + er) if (ep + er) > 0 else 0.0,
            "num_samples": self.batch_size,
        }


def main() -> None:
    args = parse_args()
    names = load_name_list(args.list_file)
    ap_calc = APCalculator(distance_thresh=args.distance_thresh)
    missing = []
    gt_root = Path(args.gt_dir)
    gt_index = scan_wireframes(gt_root)
    for index, name in enumerate(names, start=1):
        pred_vertices, pred_edges = load_wireframe_obj(Path(args.pred_dir) / f"{name}.obj")
        gt_vertices, gt_edges = load_wireframe_obj(resolve_wireframe_path(gt_root, name, gt_index))
        if len(gt_vertices) == 0:
            missing.append(name)
            continue
        ap_calc.compute_one(pred_vertices, pred_edges, gt_vertices, gt_edges)
        if index % 100 == 0:
            print(f"Processed {index}/{len(names)}")
    metrics = ap_calc.output_accuracy()
    metrics["missing_gt"] = len(missing)
    print(json.dumps(metrics, indent=2))
    if args.out_json:
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
