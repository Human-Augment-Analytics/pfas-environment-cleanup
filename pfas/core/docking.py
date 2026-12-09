"""Generate starting geometries for host + anion complexes.

Strategy (deliberately simple and transparent):
  1. Find candidate binding sites on the host:
       cation  - atoms with positive formal charge (not nitro/N-oxide N+)
       hbond   - polar H atoms (H on N or O)
       generic - spread-out heavy atoms (farthest-point sampled), so even hosts
                 with no polar groups get poses
  2. For each site, sample directions on a sphere and keep the most open ones
     (H-bond sites: only directions roughly along the X-H bond).
  3. Place the anion so its charged end (e.g. the carboxylate O's of TFA)
     points at the site, spin it about the approach axis, and push it outward
     until it no longer clashes with the host.
Each pose is then relaxed with xTB; the lowest-energy valid pose is the
binding geometry. This is a pragmatic "many starts + local optimization"
search, not an exhaustive global one.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from rdkit import Chem

from pfas.core import pose_geometry as geometry
from pfas.core.pose_rotations import fibonacci_sphere, rotation_about, rotation_aligning


@dataclass(frozen=True, kw_only=True)
class DockingConfig:
    max_poses: int = 24
    random_seed: int = 7
    directions_per_site: int = 2
    spins_per_direction: int = 2
    n_generic_sites: int = 4
    dist_cation: float = 3.4
    dist_hbond: float = 2.2
    dist_generic: float = 3.6
    clash_scale: float = geometry.INITIAL_CLASH_SCALE
    direction_samples: int = 96
    min_angle_degrees: float = 60.0
    hbond_cone_degrees: float = 50.0
    max_push: float = 2.5
    push_step: float = 0.25

    def __post_init__(self) -> None:
        for count in (
            self.max_poses,
            self.directions_per_site,
            self.spins_per_direction,
            self.direction_samples,
        ):
            if type(count) is not int or count < 1:
                raise ValueError("Pose/direction/spin counts must be positive integers")
        if type(self.n_generic_sites) is not int or self.n_generic_sites < 0:
            raise ValueError("n_generic_sites must be nonnegative")
        if type(self.random_seed) is not int or not 0 <= self.random_seed < 2**31:
            raise ValueError("seed must be a nonnegative signed 32-bit integer")
        for distance in (
            self.dist_cation,
            self.dist_hbond,
            self.dist_generic,
            self.clash_scale,
            self.max_push,
            self.push_step,
            self.min_angle_degrees,
            self.hbond_cone_degrees,
        ):
            if not math.isfinite(distance) or distance <= 0:
                raise ValueError("Docking distances/scales must be finite and positive")


@dataclass(frozen=True)
class Site:
    kind: str  # cation | hbond | generic
    atom: int
    pos: geometry.Points
    parent: int | None = None  # heavy atom bearing the polar H


def guest_anchor(
    guest_mol: Chem.Mol, coords: geometry.Points
) -> tuple[geometry.Points, geometry.Points | None]:
    """Atoms carrying the anion's charge, e.g. both carboxylate O's of TFA.

    Returns (anchor_point, axis) where axis points from the anchor toward the
    body of the anion (None for monatomic ions).
    """
    neg = [a.GetIdx() for a in guest_mol.GetAtoms() if a.GetFormalCharge() < 0]
    if not neg:
        raise ValueError("guest has no negatively charged atom; expected an anion")
    anchor = set(neg)
    for i in neg:
        for nb in guest_mol.GetAtomWithIdx(i).GetNeighbors():
            for nb2 in nb.GetNeighbors():
                if nb2.GetSymbol() in ("O", "S") and nb2.GetDegree() == 1:
                    anchor.add(nb2.GetIdx())
    anchor = sorted(anchor)
    p = coords[anchor].mean(axis=0)
    if len(coords) == 1:
        return p, None
    axis = coords.mean(axis=0) - p
    if np.linalg.norm(axis) < 1e-3:  # charge spread symmetrically (e.g. nitrate)
        heavy = [a.GetIdx() for a in guest_mol.GetAtoms() if a.GetIdx() not in anchor]
        axis = coords[heavy].mean(axis=0) - p if heavy else np.array([0.0, 0.0, 1.0])
    if np.linalg.norm(axis) < 1e-8:
        axis = np.array([0.0, 0.0, 1.0])
    return p, axis / np.linalg.norm(axis)


def _fps(points: geometry.Points, k: int, start: int = 0) -> list[int]:
    if len(points) == 0:
        return []
    chosen = [start]
    d = np.linalg.norm(points - points[start], axis=1)
    while len(chosen) < min(k, len(points)):
        nxt = int(np.argmax(d))
        chosen.append(nxt)
        d = np.minimum(d, np.linalg.norm(points - points[nxt], axis=1))
    return chosen


def find_sites(
    host_mol: Chem.Mol, coords: geometry.Points, n_generic: int
) -> list[Site]:
    sites = []
    for a in host_mol.GetAtoms():
        i = a.GetIdx()
        if a.GetFormalCharge() > 0 and not any(
            nb.GetFormalCharge() < 0 for nb in a.GetNeighbors()
        ):
            sites.append(Site("cation", i, coords[i]))
    for a in host_mol.GetAtoms():
        if a.GetSymbol() == "H" and a.GetDegree() == 1:
            nb = a.GetNeighbors()[0]
            if nb.GetSymbol() in ("N", "O"):
                sites.append(
                    Site("hbond", a.GetIdx(), coords[a.GetIdx()], parent=nb.GetIdx())
                )
    used = {s.atom for s in sites} | {s.parent for s in sites if s.parent is not None}
    heavy = [
        a.GetIdx()
        for a in host_mol.GetAtoms()
        if a.GetSymbol() != "H" and a.GetIdx() not in used
    ]
    if heavy and n_generic > 0:
        centroid = coords.mean(axis=0)
        pts = coords[heavy]
        start = int(np.argmax(np.linalg.norm(pts - centroid, axis=1)))
        for j in _fps(pts, n_generic, start):
            sites.append(Site("generic", heavy[j], coords[heavy[j]]))
    return sites


def _open_directions(
    site: Site,
    host_coords: geometry.Points,
    dist: float,
    n_pick: int,
    min_angle_deg: float = 60.0,
    cone_axis: geometry.Points | None = None,
    cone_deg: float | None = None,
    direction_samples: int = 96,
) -> list[geometry.Points]:
    dirs = fibonacci_sphere(direction_samples)
    if cone_axis is not None:
        cone_axis = cone_axis / np.linalg.norm(cone_axis)
        dirs = dirs[
            dirs @ cone_axis
            >= np.cos(np.radians(50.0 if cone_deg is None else cone_deg))
        ]
        dirs = np.vstack([cone_axis, dirs])
    if len(dirs) == 0:
        return []
    pts = site.pos + dist * dirs
    mask = np.ones(len(host_coords), bool)
    mask[site.atom] = False
    if site.parent is not None:
        mask[site.parent] = False
    others = host_coords[mask]
    if len(others) == 0:
        openness = np.full(len(dirs), dist)
    else:
        openness = np.linalg.norm(pts[:, None, :] - others[None, :, :], axis=-1).min(
            axis=1
        )
    picked = []
    for k in np.argsort(-openness):
        if all(
            np.degrees(np.arccos(np.clip(dirs[k] @ dirs[p], -1, 1))) >= min_angle_deg
            for p in picked
        ):
            picked.append(k)
        if len(picked) == n_pick:
            break
    return [dirs[k] for k in picked]


def _clash(
    host_syms: tuple[str, ...],
    host_xyz: geometry.Points,
    guest_syms: tuple[str, ...],
    guest_xyz: geometry.Points,
    scale: float,
) -> bool:
    rh = np.array([geometry.VDW.get(s, geometry.DEFAULT_VDW_RADIUS) for s in host_syms])
    rg = np.array(
        [geometry.VDW.get(s, geometry.DEFAULT_VDW_RADIUS) for s in guest_syms]
    )
    d = np.linalg.norm(host_xyz[:, None, :] - guest_xyz[None, :, :], axis=-1)
    return bool((d < scale * (rh[:, None] + rg[None, :])).any())


def generate_poses(
    *,
    host_mol: Chem.Mol,
    host_syms: tuple[str, ...],
    host_xyz: geometry.Points,
    guest_mol: Chem.Mol,
    guest_syms: tuple[str, ...],
    guest_xyz: geometry.Points,
    config: DockingConfig | None = None,
) -> list[tuple[geometry.Points, dict[str, object]]]:
    """Return rigid guest poses; perform neither optimization nor persistence."""
    config = DockingConfig() if config is None else config
    if Chem.GetFormalCharge(guest_mol) >= 0 or len(Chem.GetMolFrags(guest_mol)) != 1:
        raise ValueError("Docking supports single-fragment anionic guests only")
    _validate_component(host_mol, host_syms, host_xyz)
    _validate_component(guest_mol, guest_syms, guest_xyz)
    rng = np.random.default_rng(config.random_seed)
    anchor, axis = guest_anchor(guest_mol, guest_xyz)
    sites = find_sites(host_mol, host_xyz, config.n_generic_sites)
    per_site = config.directions_per_site * (
        1 if axis is None else config.spins_per_direction
    )
    ordered = _ordered_sites(sites, max(1, config.max_poses // per_site))
    poses = []
    for site in ordered:
        poses.extend(
            _site_poses(
                site=site,
                host_syms=host_syms,
                host_xyz=host_xyz,
                guest_syms=guest_syms,
                guest_xyz=guest_xyz,
                anchor=anchor,
                axis=axis,
                config=config,
                rng=rng,
            )
        )
    return poses[: config.max_poses]


def _ordered_sites(sites: list[Site], maximum: int) -> list[Site]:
    # Interleave chemical site types; spread each type spatially by FPS.
    queues = []
    for kind in ("cation", "hbond", "generic"):
        selected = [site for site in sites if site.kind == kind]
        if selected:
            order = _fps(np.array([site.pos for site in selected]), len(selected))
            queues.append([selected[index] for index in order])
    ordered = []
    while queues and len(ordered) < maximum:
        for queue in list(queues):
            ordered.append(queue.pop(0))
            if not queue:
                queues.remove(queue)
            if len(ordered) == maximum:
                break
    return ordered


def _site_directions(
    *, site: Site, host_xyz: geometry.Points, config: DockingConfig
) -> tuple[float, list[geometry.Points]]:
    cone_axis, cone = None, None
    if site.kind == "cation":
        distance = config.dist_cation
    elif site.kind == "hbond":
        assert site.parent is not None
        distance, cone = config.dist_hbond, config.hbond_cone_degrees
        cone_axis = site.pos - host_xyz[site.parent]
    else:
        distance = config.dist_generic
    directions = _open_directions(
        site,
        host_xyz,
        distance,
        config.directions_per_site,
        cone_axis=cone_axis,
        cone_deg=cone,
        min_angle_deg=config.min_angle_degrees,
        direction_samples=config.direction_samples,
    )
    return distance, directions


def _site_poses(
    *,
    site: Site,
    host_syms: tuple[str, ...],
    host_xyz: geometry.Points,
    guest_syms: tuple[str, ...],
    guest_xyz: geometry.Points,
    anchor: geometry.Points,
    axis: geometry.Points | None,
    config: DockingConfig,
    rng: np.random.Generator,
) -> list[tuple[geometry.Points, dict[str, object]]]:
    distance, directions = _site_directions(site=site, host_xyz=host_xyz, config=config)
    poses = []
    for direction in directions:
        spins = 1 if axis is None else config.spins_per_direction
        first_angle = rng.uniform(0, 2 * np.pi)
        for index in range(spins):
            angle = float(first_angle + 2 * np.pi * index / spins)
            base = guest_xyz - anchor
            if axis is not None:
                rotation = rotation_about(direction, angle) @ rotation_aligning(
                    axis, direction
                )
                base = base @ rotation.T
            placed = _push_outward(
                base=base,
                site=site,
                direction=direction,
                distance=distance,
                host_syms=host_syms,
                host_xyz=host_xyz,
                guest_syms=guest_syms,
                config=config,
            )
            if placed is not None:
                points, push = placed
                poses.append(
                    (
                        points,
                        {
                            "site_kind": site.kind,
                            "site_atom": site.atom,
                            "site_element": host_syms[site.atom],
                            "direction": direction.tolist(),
                            "spin_radians": angle,
                            "push_angstrom": push,
                        },
                    )
                )
    return poses


def _push_outward(
    *,
    base: geometry.Points,
    site: Site,
    direction: geometry.Points,
    distance: float,
    host_syms: tuple[str, ...],
    host_xyz: geometry.Points,
    guest_syms: tuple[str, ...],
    config: DockingConfig,
) -> tuple[geometry.Points, float] | None:
    for push in np.arange(
        0.0, config.max_push + config.push_step / 2, config.push_step
    ):
        trial = base + site.pos + (distance + push) * direction
        if not _clash(host_syms, host_xyz, guest_syms, trial, config.clash_scale):
            return trial, float(push)
    return None


def _validate_component(
    molecule: Chem.Mol, symbols: tuple[str, ...], points: geometry.Points
) -> None:
    if tuple(atom.GetSymbol() for atom in molecule.GetAtoms()) != symbols:
        raise ValueError(
            "Prepared molecular graph and coordinates must have identical atom order"
        )
    if points.shape != (len(symbols), 3) or not np.isfinite(points).all():
        raise ValueError("Component coordinates must be a finite N by 3 array")
