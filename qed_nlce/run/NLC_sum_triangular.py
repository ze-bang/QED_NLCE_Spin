#!/usr/bin/env python3
"""
NLC (Numerical Linked Cluster Expansion) summation utility for triangular lattice.
Calculates thermodynamic properties of a triangular lattice using cluster expansion.

The triangular lattice has 2 triangles per site (up and down), so the normalization
differs from pyrochlore (which has 2 sites per tetrahedron).
"""

import os
import sys
import numpy as np
import glob

# Run as a script by the workflow: make the package importable from a checkout.
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
import re
from collections import defaultdict
from scipy.optimize import curve_fit
import argparse

try:
    import h5py
    HAS_H5PY = True
except ImportError:
    HAS_H5PY = False
    print("Warning: h5py not installed. HDF5 file reading will not be available.")


class NLCExpansionTriangular:
    """NLCE calculator for triangular lattice."""
    
    def __init__(self, cluster_dir, eigenvalue_dir, temp_min=None, temp_max=None, num_temps=None,
                 measure_spin=False, SI_units=False, temp_points=None,
                 energy_unit="dimensionless"):
        """
        Initialize the NLC expansion calculator for triangular lattice.
        
        All quantities are in Kelvin:
            - Hamiltonian couplings (and hence eigenvalues) must be in Kelvin
            - Temperatures are in Kelvin
            - Energy output is in Kelvin (or J/mol if SI)
        
        Temperature grid can be specified in two ways:
            1. temp_min/temp_max/num_temps: logarithmic grid (legacy)
            2. temp_points: explicit array of temperature values (preferred for fitting)
        If temp_points is provided, temp_min/temp_max/num_temps are ignored.
        
        Args:
            cluster_dir: Directory containing cluster information files
            eigenvalue_dir: Directory containing eigenvalue files from ED calculations
            temp_min: Minimum temperature (Kelvin) — used only if temp_points is None
            temp_max: Maximum temperature (Kelvin) — used only if temp_points is None
            num_temps: Number of temperature points — used only if temp_points is None
            measure_spin: Whether to compute spin expectation values
            SI_units: Convert to SI units (J/(mol·K) for C and S, J/mol for E)
            temp_points: Explicit temperature array (Kelvin). Overrides temp_min/max/num.
                      
        SI Unit Conversion:
            - Specific heat: C_SI = R × C where R = 8.314 J/(mol·K)
            - Entropy: S_SI = R × S  
            - Energy: E_SI = R × E [J/mol] (E in Kelvin)
        """
        self.cluster_dir = cluster_dir
        self.eigenvalue_dir = eigenvalue_dir

        self.SI = SI_units
        # energy_unit: "dimensionless"/"K" (default, no conversion: kB=1,
        # E and T on the same scale) or "meV" (couplings in meV against a
        # Kelvin grid -> multiply every ED energy by 1/kB = 11.6045 K/meV;
        # stored P(T) grids are rescaled likewise). CODATA:
        # kB = 8.617333262e-2 meV/K.
        if energy_unit not in ("dimensionless", "K", "meV"):
            raise ValueError(f"energy_unit must be dimensionless/K/meV, "
                             f"got {energy_unit!r}")
        self.energy_unit = energy_unit
        self.e_scale = (1.0 / 8.617333262e-2) if energy_unit == "meV" else 1.0
        if self.e_scale != 1.0:
            print(f"Energy unit: {energy_unit} -> scaling all ED energies "
                  f"by 1/kB = {self.e_scale:.6f} K/{energy_unit}")
        self.measure_spin = measure_spin

        if temp_points is not None:
            self.temp_values = np.sort(np.asarray(temp_points, dtype=float))
        else:
            if temp_min is None or temp_max is None or num_temps is None:
                raise ValueError("Must provide either temp_points or all of temp_min/temp_max/num_temps")
            self.temp_values = np.logspace(np.log10(temp_min), np.log10(temp_max), num_temps)
        
        self.clusters = {}
        self.weights = {}
        self.subcluster_info = {}
        self.valid_weights = set()
        
    def read_clusters(self):
        """Read all cluster information from files in the cluster directory."""
        pattern = os.path.join(self.cluster_dir, "cluster_*_order_*.dat")
        cluster_files = glob.glob(pattern)
        
        for file_path in cluster_files:
            match = re.search(r'cluster_(\d+)_order_(\d+)', file_path)
            if not match:
                continue
                
            cluster_id, order = int(match.group(1)), int(match.group(2))
            
            with open(file_path, 'r') as f:
                lines = f.readlines()
                
            multiplicity = None
            num_vertices = None
            
            for line in lines:
                if line.startswith("# Multiplicity") and ":" in line:
                    mult_str = line.split(":")[-1].strip()
                    # Handle formats like "1/3 = 0.333333" or just "0.333333"
                    if "=" in mult_str:
                        mult_str = mult_str.split("=")[-1].strip()
                    # Handle fractional format like "1/3"
                    if "/" in mult_str:
                        parts = mult_str.split("/")
                        multiplicity = float(parts[0]) / float(parts[1])
                    else:
                        multiplicity = float(mult_str)
                elif line.startswith("# Number of vertices:"):
                    num_vertices = int(line.split(":")[1].strip())
                
                if multiplicity is not None and num_vertices is not None:
                    break
            
            if multiplicity is None:
                print(f"Warning: Multiplicity not found for cluster {cluster_id}")
                continue
                
            if num_vertices is None:
                print(f"Warning: Number of vertices not found for cluster {cluster_id}")
                continue
                
            self.clusters[cluster_id] = {
                'order': order,
                'multiplicity': multiplicity,
                'num_vertices': num_vertices,
                'file_path': file_path,
                'eigenvalues': None,
                # Pre-computed per-cluster thermodynamics (energy/specific_heat/
                # entropy on self.temp_values). Populated by read_eigenvalues
                # ONLY when the cluster has no full eigenvalue spectrum on disk
                # (stochastic ED: KPM_DOS / FTLM write thermo directly instead
                # of a complete spectrum). See _read_thermo_from_h5.
                'thermo': None,
            }
    
    def read_eigenvalues(self):
        """Read eigenvalues for each cluster from ED output files."""
        for cluster_id in self.clusters:
            cluster_base_dir = os.path.join(
                self.eigenvalue_dir, 
                f"cluster_{cluster_id}_order_{self.clusters[cluster_id]['order']}"
            )
            cluster_output_dir = os.path.join(cluster_base_dir, "output")
            
            # Try HDF5 file first
            h5_file = os.path.join(cluster_output_dir, "ed_results.h5")
            if HAS_H5PY and os.path.exists(h5_file):
                try:
                    with h5py.File(h5_file, 'r') as f:
                        # Preferred: a complete eigenvalue spectrum (exact ED:
                        # FULL / FULL_SYMMETRIZED / FULL_SZ_DECOMPOSED). The
                        # summation derives thermodynamics from it directly.
                        if ('/eigendata/eigenvalues' in f and
                                f['/eigendata/eigenvalues'].shape is not None and
                                f['/eigendata/eigenvalues'].size > 0):
                            eigenvalues = f['/eigendata/eigenvalues'][:]
                            self.clusters[cluster_id]['eigenvalues'] = np.array(eigenvalues)
                            continue
                        # Fallback: pre-computed thermodynamics from a stochastic
                        # backend (KPM_DOS / FTLM) that does NOT emit a full
                        # spectrum. Read C/E/S directly and interpolate onto the
                        # summation temperature grid.
                        thermo = self._read_thermo_from_h5(f)
                        if thermo is not None:
                            self.clusters[cluster_id]['thermo'] = thermo
                            continue
                except Exception as e:
                    print(f"Warning: Error reading HDF5 file for cluster {cluster_id}: {e}")
            
            # Fall back to text file
            eigenvalue_file = os.path.join(cluster_output_dir, "eigenvalues.txt")
            if os.path.exists(eigenvalue_file):
                with open(eigenvalue_file, 'r') as f:
                    eigenvalues = [float(line.strip()) for line in f if line.strip()]
                self.clusters[cluster_id]['eigenvalues'] = np.array(eigenvalues)
                continue
            
            print(f"Warning: Eigenvalue/thermo data not found for cluster {cluster_id}")

    def _read_thermo_from_h5(self, f):
        """Read pre-computed per-cluster thermodynamics from a stochastic-ED
        HDF5 file and interpolate onto ``self.temp_values``.

        Stochastic backends (KPM_DOS, FTLM) do not write a complete eigenvalue
        spectrum; instead they emit total-extensive, dimensionless (k_B=1)
        thermodynamic curves on their own temperature grid. We locate that grid
        + the energy / specific_heat / entropy datasets, then resample onto the
        summation grid so the Möbius subtraction can treat these clusters
        identically to eigenvalue-based ones.

        Returns a dict ``{energy, specific_heat, entropy}`` (each an array over
        ``self.temp_values``) with SI scaling applied to match
        :meth:`calculate_thermodynamic_quantities`, or ``None`` if no thermo
        group is present.
        """
        # Candidate dataset locations, in priority order. The C++ thermal
        # orchestrator writes the averaged curves under "ftlm/averaged/"
        # (generic group name, used for all thermal methods incl. KPM_DOS),
        # and a recombined copy under "thermodynamics/" for the Sz-decomposed
        # path.
        group_candidates = ["thermodynamics", "ftlm/averaged"]
        T_names = ["temperatures", "temperature", "T"]
        field_map = {
            "energy": ["energy", "internal_energy", "E"],
            "specific_heat": ["specific_heat", "C", "heat_capacity"],
            "entropy": ["entropy", "S"],
        }

        for grp_name in group_candidates:
            if grp_name not in f:
                continue
            grp = f[grp_name]
            # locate temperature axis
            T_src = None
            for tn in T_names:
                if tn in grp and grp[tn].size > 0:
                    T_src = np.asarray(grp[tn][:], dtype=float)
                    break
            if T_src is None:
                continue
            quantities = {}
            ok = True
            for prop, names in field_map.items():
                arr = None
                for nm in names:
                    if nm in grp and grp[nm].size == T_src.size:
                        arr = np.asarray(grp[nm][:], dtype=float)
                        break
                if arr is None:
                    ok = False
                    break
                quantities[prop] = arr
            if not ok:
                continue

            # Interpolate onto the summation grid. Sort the source by T to be
            # safe; clamp out-of-range queries to the endpoints (np.interp
            # default) — the runner uses the same temp_min/temp_max for ED and
            # summation so this only matters at the rounding edges. Warn
            # loudly if the grids genuinely disagree (standalone reruns with
            # different --temp_min/--temp_max): clamped values are flat and
            # WRONG outside the stored range.
            if (self.temp_values.min() < float(T_src.min()) * (1 - 1e-9)
                    or self.temp_values.max() > float(T_src.max()) * (1 + 1e-9)):
                print(f"  WARNING: summation temperature grid "
                      f"[{self.temp_values.min():.4g}, "
                      f"{self.temp_values.max():.4g}] extends beyond this "
                      f"cluster's stored P(T) grid [{T_src.min():.4g}, "
                      f"{T_src.max():.4g}]; out-of-range values are CLAMPED "
                      f"(flat) and wrong. Rerun ED with matching "
                      f"--temp_min/--temp_max.")
            order = np.argsort(T_src)
            # energy_unit=meV: the stored P(T) was computed with T on the
            # COUPLING (meV) scale -- rescale its temperature axis AND its
            # energy values by 1/kB; Cv and S are dimensionless, unchanged.
            T_src = T_src[order] * self.e_scale
            result = {}
            R = 6.02214076e23 * 1.380649e-23  # 8.314462618 J/(mol·K)
            for prop in field_map:
                vals = quantities[prop][order]
                interp = np.interp(self.temp_values, T_src, vals)
                if prop == "energy":
                    interp = interp * self.e_scale
                if self.SI:
                    interp = interp * R
                result[prop] = interp
            # Independent-seed resampling errors (OFTLM writes
            # std_error_<prop>): propagate so weights carry a band.
            for prop in field_map:
                key = f"std_error_{prop}"
                if key in grp and grp[key].size == T_src.size:
                    err = np.interp(
                        self.temp_values, T_src,
                        np.asarray(grp[key][:], dtype=float)[order])
                    if prop == "energy":
                        err = err * self.e_scale
                    if self.SI:
                        err = err * R
                    result[key] = err
            return result

        return None
    
    def read_subcluster_info(self):
        """Read subcluster information from the provided file."""
        self.subcluster_info = {}
        
        filepath = os.path.join(self.cluster_dir, 'subclusters_info.txt')
        if not os.path.exists(filepath):
            print(f"Warning: Subcluster info file not found at {filepath}")
            return
                
        with open(filepath, 'r') as f:
            current_cluster = None
            for line in f:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                    
                if line.startswith('Cluster'):
                    match = re.match(r'Cluster (\d+) \(Order (\d+)', line)
                    if match:
                        current_cluster = int(match.group(1))
                        self.subcluster_info[current_cluster] = {'subclusters': {}}
                        
                elif 'No subclusters' in line:
                    continue
                        
                elif 'Subclusters:' in line:
                    if current_cluster is None:
                        continue
                    subclusters_str = line.split('Subclusters:')[-1].strip()
                    if not subclusters_str:
                        continue
                        
                    pairs = re.findall(r'\((\d+),\s*(\d+)\)', subclusters_str)
                    for subcluster_id, multiplicity in pairs:
                        self.subcluster_info[current_cluster]['subclusters'][int(subcluster_id)] = int(multiplicity)
    
    def get_subclusters(self, cluster_id):
        """Get all subclusters of a given cluster with their multiplicities."""
        if hasattr(self, 'subcluster_info') and cluster_id in self.subcluster_info:
            return self.subcluster_info[cluster_id]['subclusters']
        
        # Fallback to order-based heuristic
        # WARNING: This is mathematically wrong for most cluster topologies.
        # Correct subcluster embeddings should come from subclusters_info.txt.
        import warnings
        warnings.warn(
            f"Cluster {cluster_id}: using order-based subcluster heuristic (fallback). "
            f"This likely produces incorrect NLCE weights. "
            f"Ensure subclusters_info.txt is generated correctly.",
            RuntimeWarning
        )
        subclusters = {}
        order = self.clusters[cluster_id]['order']
        for cid, data in self.clusters.items():
            if data['order'] < order:
                subclusters[cid] = 1
        return subclusters
    
    def _topological_sort_clusters(self):
        """Sort clusters in dependency order using topological sort (Kahn's algorithm)."""
        import heapq

        deps = {}
        for cluster_id in self.clusters:
            subclusters = self.get_subclusters(cluster_id)
            deps[cluster_id] = set(subclusters.keys())

        # Reverse adjacency built ONCE (true Kahn's algorithm): each
        # dependency edge is visited exactly once, instead of scanning
        # every cluster's dep-set on every pop (O(n^2) at order-8
        # cluster counts).
        dependents: dict = {cid: [] for cid in self.clusters}
        for cid, dep_set in deps.items():
            for s in dep_set:
                if s in dependents:  # tolerate dangling subcluster ids
                    dependents[s].append(cid)

        in_degree = {cid: len(d) for cid, d in deps.items()}
        # Min-heap keyed on (order, cid): deterministic pop sequence
        # without re-sorting the whole queue every iteration.
        heap = [(self.clusters[cid]['order'], cid)
                for cid, deg in in_degree.items() if deg == 0]
        heapq.heapify(heap)
        processed = set()
        sorted_clusters = []

        while heap:
            order, cluster_id = heapq.heappop(heap)
            sorted_clusters.append((cluster_id, order))
            processed.add(cluster_id)

            for cid in dependents[cluster_id]:
                in_degree[cid] -= 1
                if in_degree[cid] == 0:
                    heapq.heappush(heap, (self.clusters[cid]['order'], cid))

        if len(sorted_clusters) != len(self.clusters):
            remaining = set(self.clusters.keys()) - processed
            dangling = set()
            for cid in remaining:
                dangling |= {s for s in deps.get(cid, ())
                             if s not in self.clusters}
            print(f"WARNING: {len(remaining)} clusters have unsatisfiable "
                  f"dependencies and CANNOT get valid NLCE weights: "
                  f"{sorted(remaining)}")
            if dangling:
                print(f"WARNING: subcluster ids referenced but absent from "
                      f"the cluster set: {sorted(dangling)} -- the cluster "
                      f"directory is INCOMPLETE; regenerate it. The sum "
                      f"below silently EXCLUDES every affected branch.")
            for cid in sorted(remaining, key=lambda c: (self.clusters[c]['order'], c)):
                sorted_clusters.append((cid, self.clusters[cid]['order']))

        return sorted_clusters
    
    def calculate_thermodynamic_quantities(self, eigenvalues):
        """Calculate thermodynamic quantities from eigenvalues."""
        if eigenvalues is None or len(eigenvalues) == 0:
            print("  WARNING: Empty eigenvalue array, returning zeros")
            return {
                'energy': np.zeros_like(self.temp_values),
                'specific_heat': np.zeros_like(self.temp_values),
                'entropy': np.zeros_like(self.temp_values)
            }
        if not np.all(np.isfinite(eigenvalues)):
            print(f"  WARNING: {np.sum(~np.isfinite(eigenvalues))} non-finite eigenvalues detected, filtering")
            eigenvalues = eigenvalues[np.isfinite(eigenvalues)]
            if len(eigenvalues) == 0:
                return {
                    'energy': np.zeros_like(self.temp_values),
                    'specific_heat': np.zeros_like(self.temp_values),
                    'entropy': np.zeros_like(self.temp_values)
                }

        # energy_unit=meV: scale eigenvalues onto the Kelvin grid (1.0 for
        # the default dimensionless/K convention -- see __init__).
        if self.e_scale != 1.0:
            eigenvalues = np.asarray(eigenvalues, dtype=float) * self.e_scale
        ground_state_energy = np.min(eigenvalues)
        shifted = eigenvalues - ground_state_energy

        T = self.temp_values
        # Avoid division by zero; low-T results are overridden below.
        T_safe = np.maximum(T, 1e-12)

        # exp_terms[j, i] = exp(-shifted[j] / T[i])   shape: (n_eigs, n_temps)
        exp_terms = np.exp(-shifted[:, np.newaxis] / T_safe[np.newaxis, :])
        Z = exp_terms.sum(axis=0)                                          # (n_temps,)

        energy = (eigenvalues[:, np.newaxis] * exp_terms).sum(axis=0) / Z
        energy_sq = ((eigenvalues**2)[:, np.newaxis] * exp_terms).sum(axis=0) / Z
        specific_heat = (energy_sq - energy**2) / T_safe**2
        entropy = np.log(Z) + (energy - ground_state_energy) / T_safe

        # T→0 limit: ground-state energy, Cv→0, S→0 (third law)
        low_T = T < 1e-10
        energy = np.where(low_T, ground_state_energy, energy)
        specific_heat = np.where(low_T, 0.0, specific_heat)
        entropy = np.where(low_T, 0.0, entropy)

        if self.SI:
            R = 6.02214076e23 * 1.380649e-23  # ≈ 8.314 J/(mol·K)
            specific_heat = specific_heat * R
            entropy = entropy * R
            energy = energy * R

        return {
            'energy': energy,
            'specific_heat': specific_heat,
            'entropy': entropy,
        }
    
    def calculate_weights(self):
        """Calculate weights for all clusters using the NLC principle."""
        if not hasattr(self, 'subcluster_info') or not self.subcluster_info:
            self.read_subcluster_info()
            
        sorted_clusters = self._topological_sort_clusters()
        
        print(f"\nProcessing {len(sorted_clusters)} clusters in dependency order")
        
        self.weights = {
            'energy': {},
            'specific_heat': {},
            'entropy': {}
        }

        self.valid_weights = set()
        # Squared stochastic errors of the weights, propagated in quadrature
        # (err2_W = err2_P + sum Y^2 err2_Wsub); populated only when
        # stochastic clusters carry std_error_* datasets.
        self.weight_errs2 = {p: {} for p in ('energy', 'specific_heat', 'entropy')}
        
        for cluster_id, order in sorted_clusters:
            has_eig = self.clusters[cluster_id]['eigenvalues'] is not None
            has_thermo = self.clusters[cluster_id].get('thermo') is not None
            if not has_eig and not has_thermo:
                print(f"  Cluster {cluster_id} (order {order}): SKIPPED (no eigenvalues/thermo)")
                continue
            
            subclusters = self.get_subclusters(cluster_id)
            
            missing_subclusters = []
            for sub_id in subclusters.keys():
                if sub_id not in self.valid_weights:
                    missing_subclusters.append(sub_id)
            
            if missing_subclusters:
                print(f"  Cluster {cluster_id} (order {order}): SKIPPED - missing weights for {missing_subclusters}")
                continue
                
            if has_eig:
                quantities = self.calculate_thermodynamic_quantities(
                    self.clusters[cluster_id]['eigenvalues']
                )
            else:
                # Stochastic-ED cluster: thermodynamics already computed
                # (KPM_DOS / FTLM) and resampled onto self.temp_values.
                quantities = self.clusters[cluster_id]['thermo']
            
            for prop in ['energy', 'specific_heat', 'entropy']:
                property_value = quantities[prop].copy()
                err_arr = quantities.get(f'std_error_{prop}') \
                    if isinstance(quantities, dict) else None
                err2 = (np.square(err_arr) if err_arr is not None
                        else np.zeros_like(self.temp_values))
                for subcluster_id, multiplicity in subclusters.items():
                    if subcluster_id in self.weights[prop]:
                        property_value -= self.weights[prop][subcluster_id] * multiplicity
                        sub_err2 = self.weight_errs2[prop].get(subcluster_id)
                        if sub_err2 is not None:
                            err2 = err2 + (multiplicity ** 2) * sub_err2
                self.weights[prop][cluster_id] = property_value
                if np.any(err2 > 0):
                    self.weight_errs2[prop][cluster_id] = err2

            # Stochastic-noise diagnostic: prefer the propagated band when
            # available, else the cancellation-ratio heuristic.
            cv_err2 = self.weight_errs2['specific_heat'].get(cluster_id)
            if cv_err2 is not None:
                w_scale = float(np.max(np.abs(
                    self.weights['specific_heat'][cluster_id])))
                e_scale = float(np.max(np.sqrt(cv_err2)))
                if w_scale > 0 and e_scale > 0.5 * w_scale:
                    print(f"  WARNING: cluster {cluster_id} (order {order}): "
                          f"propagated stochastic error on W_Cv (max sigma = "
                          f"{e_scale:.3g}) is {e_scale/w_scale:.1%} of "
                          f"max|W_Cv| -- noise-dominated contribution. Raise "
                          f"the stochastic sample count or solve exactly.")
            elif not has_eig:
                p_scale = float(np.max(np.abs(quantities['specific_heat'])))
                w_scale = float(np.max(np.abs(
                    self.weights['specific_heat'][cluster_id])))
                if p_scale > 0 and w_scale < 0.05 * p_scale:
                    amp = p_scale / max(w_scale, 1e-300)
                    print(f"  WARNING: cluster {cluster_id} (order {order}, "
                          f"stochastic, no std_error data): weight "
                          f"cancellation amplifies sample noise ~{amp:.0f}x "
                          f"(max|W_Cv|/max|P_Cv| = {w_scale/p_scale:.3g}). "
                          f"Re-run ED with --oftlm_num_seeds >= 2 for a "
                          f"quantitative band.")

            self.valid_weights.add(cluster_id)
            print(f"  Cluster {cluster_id} (order {order}): OK")
    
    def perform_summation(self, max_order=None):
        """Perform NLCE summation up to specified order.
        
        Includes order 0 (single-site seed) so that entropy gets the
        ln(2)-per-site baseline and energy gets the free-spin ground state.
        """
        if max_order is None:
            max_order = max(self.clusters[cid]['order'] for cid in self.valid_weights)
        
        results = {
            'energy': np.zeros_like(self.temp_values),
            'specific_heat': np.zeros_like(self.temp_values),
            'entropy': np.zeros_like(self.temp_values)
        }
        
        # Store partial sums by order for convergence analysis
        self.partial_sums = {
            'energy': [],
            'specific_heat': [],
            'entropy': []
        }
        
        current_sums = {prop: np.zeros_like(self.temp_values) for prop in results}
        
        for order in range(0, max_order + 1):
            order_contribution = {prop: np.zeros_like(self.temp_values) for prop in results}
            
            for cluster_id in self.valid_weights:
                if self.clusters[cluster_id]['order'] == order:
                    mult = self.clusters[cluster_id]['multiplicity']
                    for prop in results:
                        order_contribution[prop] += mult * self.weights[prop][cluster_id]
            
            for prop in results:
                current_sums[prop] += order_contribution[prop]
                self.partial_sums[prop].append(current_sums[prop].copy())
            
            print(f"Order {order}: Energy contribution norm = {np.linalg.norm(order_contribution['energy']):.6e}")
        
        # Convert to arrays
        for prop in results:
            self.partial_sums[prop] = np.array(self.partial_sums[prop])
            results[prop] = current_sums[prop]
        
        return results
    
    def euler_resummation(self, partial_sums, l=3):
        """Apply Euler transformation for series acceleration."""
        n = len(partial_sums)
        if n < 2:
            return partial_sums[-1] if n > 0 else 0.0
        
        increments = [partial_sums[0]]
        for i in range(1, n):
            increments.append(partial_sums[i] - partial_sums[i-1])
        
        l_use = min(l, max(2, n - 3))
        
        if n <= l_use:
            return partial_sums[-1]
        
        bare_sum = partial_sums[n - l_use - 1] if n - l_use - 1 >= 0 else np.zeros_like(partial_sums[-1])

        tail_increments = np.asarray(increments[n - l_use:], dtype=float)

        # Euler (E,1) transform of the tail: sum_p 2^-(p+1) sum_j C(p,j) a_j -- binomial SUMS of
        # the signed increments (an earlier version used forward differences of the signed
        # increments, which is not a summation method; see qed_nlce.core.resummation).
        from qed_nlce.core.resummation import euler_weights
        w = euler_weights(len(tail_increments))
        euler_tail = np.tensordot(w, tail_increments, axes=(0, 0))

        return bare_sum + euler_tail
    
    def wynn_epsilon(self, partial_sums):
        """
        Apply Wynn's epsilon algorithm for series acceleration.
        
        Wynn's epsilon algorithm constructs a table:
        ε_{-1}^{(n)} = 0
        ε_0^{(n)} = S_n  (partial sums)
        ε_{k+1}^{(n)} = ε_{k-1}^{(n+1)} + 1/(ε_k^{(n+1)} - ε_k^{(n)})
        
        The even columns ε_{2k}^{(n)} converge to the limit faster than the
        original series.  Odd columns contain reciprocal differences and are
        NOT sequence estimates.
        
        Singularity handling: when a denominator is near-zero, the entry is
        set to a large sentinel (1e50) so that subsequent iterations also
        detect it.  The final answer is taken from the highest even column
        at row 0 whose value is not blown up.
        
        Supports both scalar sequences and array-valued sequences (one value
        per temperature point).
        """
        n = len(partial_sums)
        if n < 2:
            return partial_sums[-1] if n > 0 else 0.0
        
        SENTINEL = 1e50
        
        # Detect whether entries are scalars or arrays
        first = partial_sums[0]
        is_array = hasattr(first, '__len__')
        
        # Build epsilon table: eps[j][i] where j = column index + 1
        #   j=0 → column k=-1 (zeros)
        #   j=1 → column k=0  (partial sums)
        #   j=2 → column k=1  (reciprocal differences)
        #   ...
        if is_array:
            shape = np.asarray(first).shape
            eps = np.zeros((n + 1, n) + shape)
            for i in range(n):
                eps[1, i] = np.asarray(partial_sums[i])
            
            for j in range(2, n + 1):
                for i in range(n - j + 1):
                    diff = eps[j-1, i+1] - eps[j-1, i]
                    result = np.full(shape, SENTINEL)
                    ok = np.abs(diff) > 1e-15 * (1.0 + np.abs(eps[j-1, i]))
                    if np.any(ok):
                        result[ok] = eps[j-2, i+1][ok] + 1.0 / diff[ok]
                    eps[j, i] = result
            
            # Best estimate: highest even column (j=1,3,5,...) at row 0
            # that is not blown up (element-wise fallback).
            # Start with raw sum S_{n-1} as fallback (better than S_0=0).
            best = np.asarray(partial_sums[-1]).copy()
            for j in range(3, n + 1, 2):
                ok = np.abs(eps[j, 0]) < SENTINEL * 0.1
                best[ok] = eps[j, 0][ok]
            return best
        else:
            # Scalar path
            eps = np.zeros((n + 1, n))
            for i in range(n):
                s = partial_sums[i]
                eps[1, i] = s[0] if hasattr(s, '__len__') else s
            
            for j in range(2, n + 1):
                for i in range(n - j + 1):
                    diff = eps[j-1, i+1] - eps[j-1, i]
                    if abs(diff) < 1e-15 * (1.0 + abs(eps[j-1, i])):
                        eps[j, i] = SENTINEL
                    else:
                        eps[j, i] = eps[j-2, i+1] + 1.0 / diff
            
            # Best estimate: highest even column at row 0 that isn't blown up.
            # Fall back to raw sum S_{n-1} if all Wynn columns blow up.
            s_last = partial_sums[-1]
            best = s_last[0] if hasattr(s_last, '__len__') else s_last
            for j in range(3, n + 1, 2):
                if abs(eps[j, 0]) < SENTINEL * 0.1:
                    best = eps[j, 0]
            return best
    
    def wynn_epsilon_multi_start(self, partial_sums, max_starts=None):
        """Apply Wynn's epsilon from multiple starting indices and take the median.
        
        For a sequence S_0, S_1, ..., S_{n-1}, we apply Wynn starting from
        S_k for k = 0, 1, ..., max_starts-1.  Taking the median across
        starting points is more robust than single-start Wynn when one
        starting point happens to hit a near-singular denominator.
        
        Uses n//2 starting points (leaving at least 3 terms each) to get a
        robust median, instead of n//3 which gives too few samples.
        
        Reference: Khatami & Rigol, Phys. Rev. B 83, 134431 (2011).
        """
        n = len(partial_sums)
        if n < 3:
            return partial_sums[-1] if n > 0 else 0.0
        
        # Use up to n//2 starting points, each needing at least 3 terms
        if max_starts is None:
            max_starts = max(1, n - 2)  # all valid starting points
        max_starts = min(max_starts, max(1, n - 2))
        
        estimates = []
        for k_start in range(max_starts):
            sub_seq = partial_sums[k_start:]
            if len(sub_seq) < 3:
                break
            est = self.wynn_epsilon(sub_seq)
            estimates.append(est)
        
        if not estimates:
            return partial_sums[-1]
        
        # Take element-wise median across starting points
        estimates_arr = np.array(estimates)
        if estimates_arr.ndim == 1:
            return np.median(estimates_arr)
        else:
            return np.median(estimates_arr, axis=0)
    
    def brezinski_theta(self, partial_sums):
        """Brezinski theta algorithm for series acceleration.

        Iteratively applies the Wynn-epsilon recurrence and collects even-column
        estimates (θ₂, θ₄, …).  Returns the last stable even-column estimate at
        row 0, falling back to the last partial sum if none converge.

        Supports both scalar and array-valued sequences.
        
            θ_{-1}^{(n)} = 0
            θ_0^{(n)}    = S_n
            ω_{k}^{(n)}  = θ_{k-1}^{(n+1)} + 1/(θ_{k}^{(n+1)} - θ_{k}^{(n)})
            θ_{k+1}^{(n)}= ω_{k}^{(n+1)} + (θ_{k}^{(n+2)} - θ_{k}^{(n+1)}) / 
                           ((θ_{k}^{(n+2)} - θ_{k}^{(n+1)}) / (θ_{k}^{(n+1)} - θ_{k}^{(n)}) - 1)
        
        Equivalently, the theta algorithm consumes 3 terms per "level" and
        each level produces a higher-order estimate.  The best estimate uses
        all n terms.
        
        Ref: Brezinski, J. Comput. Appl. Math. 122, 223 (2000).
        
        Supports both scalar and array-valued sequences.
        """
        n = len(partial_sums)
        if n < 3:
            return partial_sums[-1] if n > 0 else 0.0

        seq_arr = np.array(partial_sums)      # shape (n, ...) — works for both scalar and array
        seq_range = np.max(np.abs(seq_arr), axis=0) + 1e-10
        max_allowed = 100 * seq_range
        eps_den = 1e-14

        theta_prev = np.zeros_like(seq_arr)   # θ_{k-1}: starts as zero (θ_{-1} = 0)
        theta_curr = seq_arr.copy()            # θ_0 = S_n

        evens = []
        for iteration in range(1, n):
            n_curr = theta_curr.shape[0]
            if n_curr < 2:
                break
            theta_next = np.zeros((n_curr - 1,) + theta_curr.shape[1:])
            for i in range(n_curr - 1):
                denom = theta_curr[i+1] - theta_curr[i]
                mask_small = np.abs(denom) < eps_den
                raw = np.where(mask_small, theta_curr[i+1],
                               theta_prev[i+1] + 1.0 / np.where(mask_small, 1.0, denom))
                theta_next[i] = np.where(np.abs(raw) > max_allowed, theta_curr[i+1], raw)
            theta_prev = theta_curr
            theta_curr = theta_next
            if iteration % 2 == 0 and theta_curr.shape[0] > 0:
                candidate = theta_curr[0].copy()
                if not np.any(np.abs(candidate) > max_allowed):
                    evens.append(candidate)

        if len(evens) >= 1:
            return evens[-1]
        return np.asarray(partial_sums[-1]).copy()
    
    def iterated_aitken(self, partial_sums):
        """Iterated Aitken Δ² (Shanks) transformation.
        
        Aitken's Δ² method accelerates convergence of a sequence {S_n}:
            S'_n = S_n - (S_{n+1} - S_n)² / (S_{n+2} - 2 S_{n+1} + S_n)
        
        Iterated Aitken applies this repeatedly.  Each application consumes
        2 terms: n terms → n-2 transformed terms.  After ⌊(n-1)/2⌋ levels,
        one estimate remains.  Unlike Wynn, every term contributes at every
        level regardless of parity.
        
        Supports both scalar and array inputs.
        """
        n = len(partial_sums)
        if n < 3:
            return partial_sums[-1] if n > 0 else 0.0
        
        SENTINEL = 1e50
        first = partial_sums[0]
        is_array = hasattr(first, '__len__')
        
        if is_array:
            shape = np.asarray(first).shape
            current = [np.asarray(s).copy() for s in partial_sums]
            
            while len(current) >= 3:
                new_seq = []
                for i in range(len(current) - 2):
                    denom = current[i+2] - 2*current[i+1] + current[i]
                    numer = (current[i+1] - current[i])**2
                    result = current[i].copy()
                    ok = np.abs(denom) > 1e-15 * (1 + np.abs(current[i]))
                    if np.any(ok):
                        result[ok] = current[i][ok] - numer[ok] / denom[ok]
                    # Guard against blowup
                    bad = np.abs(result) > SENTINEL * 0.1
                    result[bad] = current[i][bad]
                    new_seq.append(result)
                current = new_seq
            
            return current[-1]
        else:
            current = []
            for s in partial_sums:
                current.append(s[0] if hasattr(s, '__len__') else s)
            
            while len(current) >= 3:
                new_seq = []
                for i in range(len(current) - 2):
                    denom = current[i+2] - 2*current[i+1] + current[i]
                    numer = (current[i+1] - current[i])**2
                    if abs(denom) < 1e-15 * (1 + abs(current[i])):
                        new_seq.append(current[i])
                    else:
                        val = current[i] - numer / denom
                        if abs(val) > SENTINEL * 0.1:
                            new_seq.append(current[i])
                        else:
                            new_seq.append(val)
                current = new_seq
            
            return current[-1]
    
    def pade_approximant(self, partial_sums):
        """Padé-inspired resummation from NLCE partial sums.
        
        Given partial sums S_0, S_1, ..., S_{n-1}, treat the increments
        a_k = S_k - S_{k-1} as "series coefficients" and form the Padé
        approximant [L/M] of the generating function f(x) = Σ a_k x^k
        evaluated at x=1.
        
        We use a balanced approximant: L = ⌊(n-1)/2⌋, M = n-1-L, so that
        all n coefficients are used regardless of parity.
        
        The Padé approximant is computed via the Wynn rho algorithm on the
        increments, which is equivalent to solving the Padé equations but
        more numerically stable.
        
        Supports both scalar and array inputs.
        """
        n = len(partial_sums)
        if n < 2:
            return partial_sums[-1] if n > 0 else 0.0
        
        SENTINEL = 1e50
        first = partial_sums[0]
        is_array = hasattr(first, '__len__')
        
        if is_array:
            shape = np.asarray(first).shape
            # Increments: a_0 = S_0, a_k = S_k - S_{k-1}
            increments = [np.asarray(partial_sums[0]).copy()]
            for k in range(1, n):
                increments.append(np.asarray(partial_sums[k]) - np.asarray(partial_sums[k-1]))
            
            # Build Padé table via epsilon algorithm on the cumulative sums
            # of increments (which are just the partial sums themselves).
            # Use the Shanks/Padé connection: the [L/M] Padé at x=1 equals
            # the Shanks transform e_M(S_L+M) when L+M = n-1.
            # 
            # For balanced [L/M], we want M = ⌊(n-1)/2⌋.
            # The Shanks e_M transform is exactly Wynn ε_{2M}^{(0)} applied
            # to the first 2M+1 terms... but we want to use ALL n terms.
            #
            # Instead, use the iterated Shanks approach: apply Aitken Δ² 
            # repeatedly to the increments' partial sums.  This is equivalent
            # to the diagonal Padé approximant and uses all terms.
            
            # Actually, the cleanest Padé approach for NLCE:
            # Solve the linear system for [L/M] directly.
            L = (n - 1) // 2
            M = n - 1 - L
            
            # P(x)/Q(x) where P has degree L, Q has degree M, Q(0)=1
            # f(x) Q(x) - P(x) = O(x^n) where f(x) = Σ a_k x^k
            # We need: Σ_{j=0}^{M} q_j a_{k-j} = 0 for k = L+1, ..., L+M
            # with q_0 = 1
            
            # Build per-temperature Padé (vectorized)
            a = np.array([np.asarray(inc) for inc in increments])  # (n, *shape)
            original_shape = shape
            # Flatten spatial dims for batch processing
            a_flat = a.reshape(n, -1)  # (n, n_pts)
            n_pts = a_flat.shape[1]
            
            result = np.asarray(partial_sums[-1]).copy().ravel()
            
            for pt in range(n_pts):
                a_pt = a_flat[:, pt]
                # Build M×M Toeplitz-like system for denominator coefficients
                # Σ_{j=1}^{M} q_j * a_{L+1+i-j} = -a_{L+1+i} for i=0..M-1
                if M == 0:
                    result[pt] = np.sum(a_pt)
                    continue
                mat = np.zeros((M, M))
                rhs = np.zeros(M)
                for i in range(M):
                    for j in range(M):
                        idx = L + 1 + i - (j + 1)
                        if 0 <= idx < n:
                            mat[i, j] = a_pt[idx]
                    rhs[i] = -a_pt[L + 1 + i] if L + 1 + i < n else 0.0
                
                try:
                    q = np.linalg.solve(mat, rhs)
                except np.linalg.LinAlgError:
                    continue  # keep raw sum fallback
                
                # Q(1) = 1 + Σ q_j
                Q1 = 1.0 + np.sum(q)
                if abs(Q1) < 1e-15:
                    continue
                
                # P(x) = Σ_{k=0}^{L} p_k x^k where p_k = a_k + Σ_{j=1}^{min(k,M)} q_j a_{k-j}
                P1 = 0.0
                for k in range(L + 1):
                    p_k = a_pt[k]
                    for j in range(1, min(k, M) + 1):
                        p_k += q[j-1] * a_pt[k - j]
                    P1 += p_k  # x=1
                
                val = P1 / Q1
                if abs(val) < SENTINEL * 0.1:
                    result[pt] = val
            
            return result.reshape(original_shape)
        else:
            # Scalar path
            S = []
            for s in partial_sums:
                S.append(s[0] if hasattr(s, '__len__') else s)
            
            a = [S[0]]
            for k in range(1, n):
                a.append(S[k] - S[k-1])
            
            L = (n - 1) // 2
            M = n - 1 - L
            
            if M == 0:
                return sum(a)
            
            mat = np.zeros((M, M))
            rhs = np.zeros(M)
            for i in range(M):
                for j in range(M):
                    idx = L + 1 + i - (j + 1)
                    if 0 <= idx < n:
                        mat[i, j] = a[idx]
                rhs[i] = -a[L + 1 + i] if L + 1 + i < n else 0.0
            
            try:
                q = np.linalg.solve(mat, rhs)
            except np.linalg.LinAlgError:
                return S[-1]
            
            Q1 = 1.0 + np.sum(q)
            if abs(Q1) < 1e-15:
                return S[-1]
            
            P1 = 0.0
            for k in range(L + 1):
                p_k = a[k]
                for j in range(1, min(k, M) + 1):
                    p_k += q[j-1] * a[k - j]
                P1 += p_k
            
            val = P1 / Q1
            return val if abs(val) < SENTINEL * 0.1 else S[-1]
    
    def entropy_derived_specific_heat(self, results):
        """Compute specific heat from C(T) = T dS/dT using the NLCE entropy.
        
        The entropy series converges ~1 order faster than the specific heat
        series for frustrated systems.  Computing the derivative numerically
        from the resummed entropy therefore extends the reliable C(T) window
        to lower temperatures.
        
        Uses log-spaced finite differences for accuracy on a log-T grid.
        """
        T = self.temp_values
        S = results['entropy']
        
        # Use log-T derivative: dS/dT = (1/T) dS/d(lnT)
        # This is more accurate on the typical log-spaced temperature grid
        lnT = np.log(T)
        dS_dlnT = np.gradient(S, lnT)
        
        # C = T dS/dT = dS/d(lnT)
        C_derived = dS_dlnT
        
        return C_derived
    
    def perform_resummed_summation(self, max_order=None, method='euler'):
        """Perform NLCE summation with resummation.
        
        Methods:
            'none'/'direct': No resummation, bare partial sums.
            'euler': Euler transformation (Tang-Khatami-Rigol).
            'wynn': Single-start Wynn epsilon.
            'wynn_multi': Multi-start Wynn epsilon with median.
            'brezinski': Brezinski theta algorithm (no even/odd waste).
            'aitken': Iterated Aitken delta-squared (no even/odd waste).
            'pade': Balanced Pade approximant [L/M] (no even/odd waste).
            'entropy_derived': Resum entropy with Euler, then C = T dS/dT.
        """
        raw_results = self.perform_summation(max_order)
        
        # For entropy_derived, resum entropy first, then derive C
        if method == 'entropy_derived':
            results = {}
            # Resum entropy and energy with Euler (best behaved for integrals)
            for prop in ['energy', 'entropy']:
                resummed = np.zeros_like(self.temp_values)
                for i in range(len(self.temp_values)):
                    seq = self.partial_sums[prop][:, i]
                    resummed[i] = self.euler_resummation(seq)
                results[prop] = resummed
            # Derive C(T) = T dS/dT from the resummed entropy
            results['specific_heat'] = self.entropy_derived_specific_heat(results)
            # Also store the direct-resummed C for comparison
            direct_cv = np.zeros_like(self.temp_values)
            for i in range(len(self.temp_values)):
                seq = self.partial_sums['specific_heat'][:, i]
                direct_cv[i] = self.euler_resummation(seq)
            results['specific_heat_direct'] = direct_cv
            print("Specific heat computed via entropy derivative: C(T) = T dS/dT")
            return results
        
        results = {}
        for prop in ['energy', 'specific_heat', 'entropy']:
            if method == 'euler':
                # Apply Euler at each temperature
                resummed = np.zeros_like(self.temp_values)
                for i in range(len(self.temp_values)):
                    seq = self.partial_sums[prop][:, i]
                    resummed[i] = self.euler_resummation(seq)
                results[prop] = resummed
            elif method == 'wynn':
                # Apply Wynn's epsilon algorithm at each temperature
                resummed = np.zeros_like(self.temp_values)
                for i in range(len(self.temp_values)):
                    seq = [self.partial_sums[prop][j, i] for j in range(len(self.partial_sums[prop]))]
                    seq_arr = [np.array([s]) for s in seq]
                    result = self.wynn_epsilon(seq_arr)
                    resummed[i] = result[0] if hasattr(result, '__len__') else result
                results[prop] = resummed
            elif method == 'wynn_multi':
                # Multi-start Wynn with median
                resummed = self.wynn_epsilon_multi_start(self.partial_sums[prop])
                results[prop] = resummed
            elif method == 'brezinski':
                resummed = self.brezinski_theta(self.partial_sums[prop])
                results[prop] = resummed
            elif method == 'aitken':
                resummed = self.iterated_aitken(self.partial_sums[prop])
                results[prop] = resummed
            elif method == 'pade':
                resummed = self.pade_approximant(self.partial_sums[prop])
                results[prop] = resummed
            else:
                results[prop] = raw_results[prop]
        
        return results
    
    def save_results(self, results, output_dir, max_order):
        """Save NLCE results to files."""
        os.makedirs(output_dir, exist_ok=True)
        
        # Temperatures are already in Kelvin
        temp_output = self.temp_values
        temp_unit = 'K'
        
        # Units for thermodynamic quantities
        if self.SI:
            cv_unit = 'J/(mol*K)'
            s_unit = 'J/(mol*K)'
            e_unit = 'J/mol'
        else:
            cv_unit = 'kB'
            s_unit = 'kB'
            e_unit = 'K'
        
        # Save specific heat
        output_file = os.path.join(output_dir, 'nlc_specific_heat.txt')
        data = np.column_stack([temp_output, results['specific_heat']])
        header = f'Temperature({temp_unit})  Specific_Heat({cv_unit})'
        np.savetxt(output_file, data, header=header, comments='# ')
        print(f"Specific heat saved to {output_file}")
        
        # Save entropy-derived specific heat comparison if available
        if 'specific_heat_direct' in results:
            output_file = os.path.join(output_dir, 'nlc_specific_heat_direct.txt')
            data = np.column_stack([temp_output, results['specific_heat_direct']])
            header = f'Temperature({temp_unit})  Specific_Heat_Direct({cv_unit})'
            np.savetxt(output_file, data, header=header, comments='# ')
            print(f"Direct specific heat (for comparison) saved to {output_file}")
        
        # Save energy
        output_file = os.path.join(output_dir, 'nlc_energy.txt')
        data = np.column_stack([temp_output, results['energy']])
        header = f'Temperature({temp_unit})  Energy({e_unit})'
        np.savetxt(output_file, data, header=header, comments='# ')
        print(f"Energy saved to {output_file}")
        
        # Save entropy
        output_file = os.path.join(output_dir, 'nlc_entropy.txt')
        data = np.column_stack([temp_output, results['entropy']])
        header = f'Temperature({temp_unit})  Entropy({s_unit})'
        np.savetxt(output_file, data, header=header, comments='# ')
        print(f"Entropy saved to {output_file}")
        
        # Save order-by-order results for convergence analysis
        for prop in ['specific_heat', 'energy', 'entropy']:
            output_file = os.path.join(output_dir, f'nlc_{prop}_by_order.txt')
            header = f'Temperature({temp_unit})  ' + '  '.join([f'Order_{i}' for i in range(len(self.partial_sums[prop]))])
            data = np.column_stack([temp_output] + [self.partial_sums[prop][i] for i in range(len(self.partial_sums[prop]))])
            np.savetxt(output_file, data, header=header, comments='# ')
    
    def plot_results(self, results, output_dir, max_order):
        """Plot NLCE results (the kernel's own script only; ``qed-nlce`` runs write no plots)."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        os.makedirs(output_dir, exist_ok=True)
        
        # Temperatures are already in Kelvin
        temp_plot = self.temp_values
        temp_label = 'Temperature (K)'
        
        # Units for thermodynamic quantities
        if self.SI:
            cv_label = 'Specific Heat (J/(mol·K))'
            s_label = 'Entropy (J/(mol·K))'
            e_label = 'Energy (J/mol)'
        else:
            cv_label = 'Specific Heat (k_B)'
            s_label = 'Entropy (k_B)'
            e_label = 'Energy (K)'
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        # Specific heat
        ax = axes[0, 0]
        ax.semilogx(temp_plot, results['specific_heat'], 'b-', lw=2, label='C(T)')
        if 'specific_heat_direct' in results:
            ax.semilogx(temp_plot, results['specific_heat_direct'], 'b--', lw=1.5, alpha=0.6,
                        label='C(T) direct resum')
            ax.legend(loc='best', fontsize=8)
        ax.set_xlabel(temp_label)
        ax.set_ylabel(cv_label)
        ax.set_title(f'Specific Heat (NLCE order {max_order})')
        ax.grid(True, alpha=0.3)
        
        # Energy
        ax = axes[0, 1]
        ax.semilogx(temp_plot, results['energy'], 'r-', lw=2)
        ax.set_xlabel(temp_label)
        ax.set_ylabel(e_label)
        ax.set_title(f'Energy (NLCE order {max_order})')
        ax.grid(True, alpha=0.3)
        
        # Entropy
        ax = axes[1, 0]
        ax.semilogx(temp_plot, results['entropy'], 'g-', lw=2)
        ax.set_xlabel(temp_label)
        ax.set_ylabel(s_label)
        ax.set_title(f'Entropy (NLCE order {max_order})')
        ax.grid(True, alpha=0.3)
        
        # Convergence
        ax = axes[1, 1]
        colors = plt.cm.viridis(np.linspace(0, 1, len(self.partial_sums['specific_heat'])))
        for i, ps in enumerate(self.partial_sums['specific_heat']):
            ax.semilogx(temp_plot, ps, color=colors[i], lw=1.5, label=f'Order {i}')
        ax.set_xlabel(temp_label)
        ax.set_ylabel(cv_label)
        ax.set_title('Order-by-order Convergence')
        ax.legend(loc='best', fontsize=8)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'nlc_results.png'), dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Plot saved to {os.path.join(output_dir, 'nlc_results.png')}")


_RESUM_ALIAS = {
    'direct': 'none',
    'auto': 'euler',
    'shanks': 'wynn',
    'theta': 'brezinski',
    'robust': 'wynn',
}


def summarize(cluster_dir, eigenvalue_dir, *, temp_min=0.01, temp_max=10.0, temp_bins=100,
              temp_points_file=None, max_order=None, measure_spin=False, SI_units=False,
              energy_unit='dimensionless', resummation='none'):
    """The triangular NLCE sum of one run's clusters: (NLCExpansionTriangular, results dict, max_order, method).
    Used in-process by the ``qed-nlce`` workflow and by :func:`main`."""
    print("="*80)
    print("NLCE Summation for Triangular Lattice")
    print("="*80)

    print(f"\nAll quantities in Kelvin (eigenvalues and temperatures must be in K)")

    if SI_units:
        print(f"SI units enabled: C, S in J/(mol·K), E in J/mol")

    # Load explicit temperature points if provided
    temp_points = None
    if temp_points_file:
        temp_points = np.loadtxt(temp_points_file)
        print(f"Using {len(temp_points)} explicit temperature points from {temp_points_file}")

    # Initialize calculator
    if temp_points is not None:
        nlc = NLCExpansionTriangular(
            cluster_dir=cluster_dir,
            eigenvalue_dir=eigenvalue_dir,
            measure_spin=measure_spin,
            SI_units=SI_units,
            temp_points=temp_points,
            energy_unit=energy_unit
        )
    else:
        nlc = NLCExpansionTriangular(
            cluster_dir=cluster_dir,
            eigenvalue_dir=eigenvalue_dir,
            temp_min=temp_min,
            temp_max=temp_max,
            num_temps=temp_bins,
            measure_spin=measure_spin,
            SI_units=SI_units,
            energy_unit=energy_unit
        )

    # Read data
    print("\nReading cluster information...")
    nlc.read_clusters()
    print(f"Found {len(nlc.clusters)} clusters")

    print("\nReading eigenvalues...")
    nlc.read_eigenvalues()

    print("\nReading subcluster information...")
    nlc.read_subcluster_info()

    # Calculate weights
    print("\nCalculating NLCE weights...")
    nlc.calculate_weights()
    print(f"Valid weights calculated for {len(nlc.valid_weights)} clusters")

    # Determine max order
    if max_order is None:
        max_order = max(nlc.clusters[cid]['order'] for cid in nlc.valid_weights)

    # Perform summation
    print(f"\nPerforming NLCE summation up to order {max_order}...")
    # Cross-pipeline alias normalisation: map names that other kernels
    # expose (e.g. 'direct', 'shanks', 'theta', 'robust', 'auto') onto
    # this kernel's native vocabulary.
    resum = _RESUM_ALIAS.get(resummation, resummation)
    if resum != resummation:
        print(f"Note: --resummation={resummation} mapped to '{resum}' "
              f"in the NLC_sum_triangular kernel.")
    if resum != 'none':
        print(f"Using {resum} resummation")
        results = nlc.perform_resummed_summation(max_order, method=resum)
    else:
        results = nlc.perform_summation(max_order)
    return nlc, results, max_order, resum


def result_tree(nlc, results, method):
    """The arrays of one point for ``nlce.h5`` (layout: :mod:`qed_nlce.results`)."""
    n = len(nlc.partial_sums['energy'])
    tree = {"T": np.asarray(nlc.temp_values, dtype=float), "orders": np.arange(n, dtype=int),
            "_attrs": {"kernel": "triangular"}}
    for prop in ('energy', 'specific_heat', 'entropy'):
        tree[prop] = {"value": np.asarray(results[prop]), "partial": np.asarray(nlc.partial_sums[prop]),
                      "_attrs": {"method": method}}
    if 'specific_heat_direct' in results:
        tree['specific_heat']['direct'] = np.asarray(results['specific_heat_direct'])
    return tree


def main():
    parser = argparse.ArgumentParser(description='NLCE summation for triangular lattice')
    parser.add_argument('--cluster_dir', type=str, required=True, 
                       help='Directory containing cluster information files')
    parser.add_argument('--eigenvalue_dir', type=str, required=True,
                       help='Directory containing ED output files')
    parser.add_argument('--output_dir', type=str, required=True,
                       help='Output directory for NLCE results')
    parser.add_argument('--temp_min', type=float, default=0.01,
                       help='Minimum temperature')
    parser.add_argument('--temp_max', type=float, default=10.0,
                       help='Maximum temperature')
    parser.add_argument('--temp_bins', type=int, default=100,
                       help='Number of temperature points')
    parser.add_argument('--temp_points_file', type=str, default=None,
                       help='File containing explicit temperature points (one per line, in Kelvin). '
                            'Overrides --temp_min/--temp_max/--temp_bins.')
    parser.add_argument('--max_order', type=int, default=None,
                       help='Maximum order for summation')
    parser.add_argument('--measure_spin', action='store_true',
                       help='Compute spin expectation values')
    parser.add_argument('--SI_units', action='store_true',
                       help='Convert to SI units: C,S in J/(mol·K), E in J/mol.')
    parser.add_argument('--energy_unit', type=str, default='dimensionless',
                       choices=['dimensionless', 'K', 'meV'],
                       help='Unit of the ED energies relative to the temperature '
                            'grid. Default (dimensionless / K): kB=1, T and E on '
                            'the same scale -- no conversion (the historical '
                            'behaviour). meV: couplings were written in meV and '
                            'the temperature grid is in KELVIN -> all energies '
                            '(eigenvalues, stored P(T) curves and their grids) '
                            'are multiplied by 1/kB = 11.6045 K/meV.')
    parser.add_argument('--resummation', type=str, default='none',
                       choices=['none', 'direct', 'auto', 'euler', 'wynn',
                                'wynn_multi', 'brezinski', 'aitken', 'pade',
                                'shanks', 'theta', 'robust',
                                'entropy_derived'],
                       help='Resummation method: none, euler, wynn, wynn_multi, '
                            'brezinski, aitken, pade, or entropy_derived. '
                            'Aliases: direct==none, shanks==wynn, theta==brezinski, '
                            'robust==wynn, auto==euler.')
    
    args = parser.parse_args()

    nlc, results, max_order, _ = summarize(
        args.cluster_dir, args.eigenvalue_dir, temp_min=args.temp_min, temp_max=args.temp_max,
        temp_bins=args.temp_bins, temp_points_file=args.temp_points_file, max_order=args.max_order,
        measure_spin=args.measure_spin, SI_units=args.SI_units, energy_unit=args.energy_unit,
        resummation=args.resummation)

    # Save results
    print("\nSaving results...")
    nlc.save_results(results, args.output_dir, max_order)
    
    # Plot results
    print("\nPlotting results...")
    nlc.plot_results(results, args.output_dir, max_order)
    
    print("\n" + "="*80)
    print("NLCE summation completed!")
    print("="*80)


if __name__ == "__main__":
    main()
