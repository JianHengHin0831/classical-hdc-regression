use std::cell::RefCell;
use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

use ndarray::{s, Array1, Array2, Axis};
use num_complex::Complex64;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use purr::feature::{AtomKind, BondKind, Charge, Configuration};
use purr::graph::{Atom, Builder};
use purr::read::read;
use rayon::prelude::*;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};

// ---------------------------------------------------------------------------
// 1. Thread-local Scratchpad for Zero-Allocation Real FFT
// ---------------------------------------------------------------------------

struct FftScratch {
    buf_a: Vec<f64>,
    buf_b: Vec<f64>,
    spec_a: Vec<Complex64>,
    spec_b: Vec<Complex64>,
    scratch_fwd: Vec<Complex64>,
    scratch_inv: Vec<Complex64>,
}

impl FftScratch {
    fn new(r2c: &Arc<dyn RealToComplex<f64>>, c2r: &Arc<dyn ComplexToReal<f64>>, d: usize) -> Self {
        let complex_len = d / 2 + 1;
        Self {
            buf_a: vec![0.0; d],
            buf_b: vec![0.0; d],
            spec_a: vec![Complex64::new(0.0, 0.0); complex_len],
            spec_b: vec![Complex64::new(0.0, 0.0); complex_len],
            scratch_fwd: r2c.make_scratch_vec(),
            scratch_inv: c2r.make_scratch_vec(),
        }
    }
}

fn hrr_bind_rows(a: &Array2<f64>, b: &Array2<f64>) -> Array2<f64> {
    let n_rows = a.nrows();
    let d = a.ncols();

    if d == 0 || n_rows == 0 {
        return Array2::zeros((n_rows, d));
    }

    let mut planner = RealFftPlanner::<f64>::new();
    let r2c = planner.plan_fft_forward(d);
    let c2r = planner.plan_fft_inverse(d);

    let complex_len = d / 2 + 1;
    let inv_d = 1.0 / d as f64;

    let r2c_ref = Arc::clone(&r2c);
    let c2r_ref = Arc::clone(&c2r);
    thread_local! {
        static SCRATCH: RefCell<Option<(usize, FftScratch)>> = const { RefCell::new(None) };
    }

    let rows: Vec<Vec<f64>> = (0..n_rows)
        .into_par_iter()
        .map(|i| {
            let a_row = a.row(i);
            let b_row = b.row(i);

            SCRATCH.with(|cell| {
                let mut borrow = cell.borrow_mut();
                if borrow.as_ref().map_or(true, |(sz, _)| *sz != d) {
                    *borrow = Some((d, FftScratch::new(&r2c_ref, &c2r_ref, d)));
                }
                let s = &mut borrow.as_mut().unwrap().1;

                s.buf_a.iter_mut().zip(a_row.iter()).for_each(|(dst, src)| *dst = *src);
                s.buf_b.iter_mut().zip(b_row.iter()).for_each(|(dst, src)| *dst = *src);

                r2c_ref
                    .process_with_scratch(&mut s.buf_a, &mut s.spec_a, &mut s.scratch_fwd)
                    .expect("r2c failed");
                r2c_ref
                    .process_with_scratch(&mut s.buf_b, &mut s.spec_b, &mut s.scratch_fwd)
                    .expect("r2c failed");

                for k in 0..complex_len {
                    s.spec_a[k] *= s.spec_b[k];
                }

                c2r_ref
                    .process_with_scratch(&mut s.spec_a, &mut s.buf_a, &mut s.scratch_inv)
                    .expect("c2r failed");
                s.buf_a.iter().map(|v| v * inv_d).collect::<Vec<f64>>()
            })
        })
        .collect();

    let flat: Vec<f64> = rows.into_iter().flatten().collect();
    Array2::from_shape_vec((n_rows, d), flat).unwrap()
}

fn roll_row(src: &ndarray::ArrayView1<f64>, shift: isize) -> Vec<f64> {
    let d = src.len();
    if d == 0 {
        return vec![];
    }
    let s = ((shift % d as isize) + d as isize) as usize % d;
    let mut out = vec![0.0; d];
    for i in 0..d {
        out[(i + s) % d] = src[i];
    }
    out
}

// ---------------------------------------------------------------------------
// 2. Message Passing Engine
// ---------------------------------------------------------------------------

fn encode_single_molecule(
    node_hv: &Array2<f64>,
    local_srcs: &[usize],
    local_dsts: &[usize],
    local_weights: &[f64],
    depth: usize,
    normalize: bool,
    batch_has_edges: bool,
) -> (Array1<f64>, Array1<f64>) {
    let n = node_hv.nrows();
    let d = node_hv.ncols();

    let mut current_layer = node_hv.clone();
    let mut multibundle_sum = node_hv.clone();

    if depth > 0 && !local_srcs.is_empty() {
        let mut aggregated = Array2::zeros((n, d));

        for _layer in 0..depth {
            aggregated.fill(0.0);
            for e in 0..local_srcs.len() {
                let s = local_srcs[e];
                let dt = local_dsts[e];
                let w = if local_weights.is_empty() { 1.0 } else { local_weights[e] };
                for j in 0..d {
                    aggregated[[s, j]] += w * current_layer[[dt, j]];
                }
            }

            let hr = hrr_bind_rows(&current_layer, &aggregated);

            if normalize {
                current_layer = Array2::zeros((n, d));
                for i in 0..n {
                    let mut norm = 0.0f64;
                    for j in 0..d {
                        norm += hr[[i, j]] * hr[[i, j]];
                    }
                    let inv_norm = 1.0 / (norm.sqrt() + 1e-8);
                    for j in 0..d {
                        current_layer[[i, j]] = hr[[i, j]] * inv_norm;
                    }
                }
            } else {
                current_layer = hr;
            }

            multibundle_sum += &current_layer;
        }
    } else if depth > 0 && !batch_has_edges {
        for _ in 0..depth {
            multibundle_sum += &current_layer;
        }
    }

    let node_term = node_hv.sum_axis(Axis(0));
    let graph_emb = multibundle_sum.sum_axis(Axis(0));

    (graph_emb, node_term)
}

fn encode_batch_inner(
    codebook: &Array2<f64>,
    feature_indices: &Array1<i64>,
    edge_index: &Array2<i64>,
    batch_indices: &Array1<i64>,
    num_graphs: usize,
    depth: usize,
    normalize: bool,
    edge_weights: Option<&Array1<f64>>,
    chiral_tags: Option<&Array1<i8>>,
    chirality_residual_weight: f64,
) -> (Array2<f64>, Array2<f64>) {
    let n = feature_indices.len();
    let d = codebook.ncols();
    let batch_has_edges = edge_index.ncols() > 0;

    let mut node_hv = Array2::zeros((n, d));
    let alpha = chirality_residual_weight.max(0.0);
    for i in 0..n {
        let idx = feature_indices[i] as usize;
        let base_row = codebook.row(idx);

        if let Some(tags) = chiral_tags {
            let tag = tags[i];
            if tag == 1 || tag == 2 {
                let shift = if tag == 1 { 1 } else { -1 };
                let rolled = roll_row(&base_row, shift);

                let mut norm = 0.0f64;
                for col in 0..d {
                    let mixed = base_row[col] + alpha * rolled[col];
                    node_hv[[i, col]] = mixed;
                    norm += mixed * mixed;
                }

                let inv_norm = 1.0 / (norm.sqrt() + 1e-8);
                for col in 0..d {
                    node_hv[[i, col]] *= inv_norm;
                }
            } else {
                node_hv.row_mut(i).assign(&base_row);
            }
        } else {
            node_hv.row_mut(i).assign(&base_row);
        }
    }

    let mut mol_node_start = vec![0usize; num_graphs + 1];
    for i in 0..n {
        mol_node_start[batch_indices[i] as usize + 1] += 1;
    }
    for g in 0..num_graphs {
        mol_node_start[g + 1] += mol_node_start[g];
    }

    let mut mol_edges: Vec<(Vec<usize>, Vec<usize>, Vec<f64>)> = vec![(vec![], vec![], vec![]); num_graphs];
    if batch_has_edges {
        let global_srcs = edge_index.row(0);
        let global_dsts = edge_index.row(1);
        for e in 0..global_srcs.len() {
            let s = global_srcs[e] as usize;
            let g = batch_indices[s] as usize;
            let offset = mol_node_start[g];
            mol_edges[g].0.push(s - offset);
            mol_edges[g].1.push(global_dsts[e] as usize - offset);

            if let Some(ew) = edge_weights {
                mol_edges[g].2.push(ew[e]);
            }
        }
    }

    let results: Vec<(Array1<f64>, Array1<f64>)> = (0..num_graphs)
        .into_par_iter()
        .map(|g| {
            let start = mol_node_start[g];
            let end = mol_node_start[g + 1];
            let mol_nodes = node_hv.slice(s![start..end, ..]).to_owned();
            let (ref local_srcs, ref local_dsts, ref local_weights) = mol_edges[g];
            encode_single_molecule(
                &mol_nodes,
                local_srcs,
                local_dsts,
                local_weights,
                depth,
                normalize,
                batch_has_edges,
            )
        })
        .collect();

    let mut graph_embedding = Array2::zeros((num_graphs, d));
    let mut node_terms = Array2::zeros((num_graphs, d));
    for (g, (ge, nt)) in results.into_iter().enumerate() {
        graph_embedding.row_mut(g).assign(&ge);
        node_terms.row_mut(g).assign(&nt);
    }

    (graph_embedding, node_terms)
}

// ---------------------------------------------------------------------------
// 3. Fast SMILES Parsing & Graph Construction (Purr-based)
// ---------------------------------------------------------------------------

fn atom_symbol(atom: &Atom) -> Option<String> {
    let raw = match &atom.kind {
        AtomKind::Star => return None,
        AtomKind::Aliphatic(a) => a.to_string(),
        AtomKind::Aromatic(a) => a.to_string(),
        AtomKind::Bracket { symbol, .. } => symbol.to_string(),
    };
    let mut chars = raw.chars();
    match chars.next() {
        Some(first) => Some(first.to_uppercase().to_string() + chars.as_str()),
        None => Some(raw),
    }
}

fn charge_to_i8(charge: &Option<Charge>) -> i8 {
    match charge {
        None => 0,
        Some(c) => c.into(),
    }
}

fn extract_feature(
    atom: &Atom,
    feature: &str,
    atom_to_idx: &HashMap<String, usize>,
) -> Result<i64, String> {
    match feature {
        "element" => {
            let sym = atom_symbol(atom).ok_or_else(|| "Star atoms not supported".to_string())?;
            atom_to_idx
                .get(&sym)
                .map(|&idx| idx as i64)
                .ok_or_else(|| format!("Atom '{}' not in supported atom types", sym))
        }
        "degree" => Ok(atom.bonds.len().min(5) as i64),
        "charge" => {
            let c = match &atom.kind {
                AtomKind::Bracket { charge, .. } => charge_to_i8(charge),
                _ => 0,
            };
            Ok(if c == 0 { 0 } else if c > 0 { 1 } else { 2 })
        }
        "hydrogens" => Ok(atom.suppressed_hydrogens().min(3) as i64),
        "aromatic" => Ok(if atom.is_aromatic() { 1 } else { 0 }),
        _ => Err(format!("Unknown feature: {}", feature)),
    }
}

fn compute_mol_diameter(n_atoms: usize, adj: &[Vec<usize>]) -> usize {
    if n_atoms <= 1 {
        return 0;
    }
    let mut max_dist = 0;
    let mut dist = vec![0usize; n_atoms];
    let mut visited = vec![false; n_atoms];
    let mut queue = VecDeque::with_capacity(n_atoms);

    for start in 0..n_atoms {
        visited.fill(false);
        queue.clear();
        visited[start] = true;
        dist[start] = 0;
        queue.push_back(start);

        while let Some(u) = queue.pop_front() {
            let d = dist[u];
            if d > max_dist {
                max_dist = d;
            }
            for &v in &adj[u] {
                if !visited[v] {
                    visited[v] = true;
                    dist[v] = d + 1;
                    queue.push_back(v);
                }
            }
        }
    }
    max_dist
}

fn prepare_batch_inner(
    smiles_list: &[String],
    atom_to_idx: &HashMap<String, usize>,
    feature_names: &[String],
    feature_bins: &[usize],
    use_bond_types: bool,
    bond_residual_weight: f64,
    use_chirality: bool,
    compute_diameter: bool,
) -> Result<
    (
        Array1<i64>,
        Array2<i64>,
        Array1<i64>,
        usize,
        Option<Array1<f64>>,
        Option<Array1<i8>>,
        Array2<f64>,
    ),
    String,
> {
    let mut all_feature_indices: Vec<i64> = Vec::new();
    let mut all_srcs: Vec<i64> = Vec::new();
    let mut all_dsts: Vec<i64> = Vec::new();
    let mut all_weights: Vec<f64> = Vec::new();
    let mut all_chiral_tags: Vec<i8> = Vec::new();
    let mut all_batch: Vec<i64> = Vec::new();

    let num_graphs = smiles_list.len();
    let mut global_attrs = Array2::zeros((num_graphs, 2));

    let mut node_offset: i64 = 0;

    for (mol_idx, smi) in smiles_list.iter().enumerate() {
        let mut builder = Builder::new();
        if read(smi, &mut builder, None).is_err() {
            continue;
        }
        let atoms = match builder.build() {
            Ok(a) => a,
            Err(_) => continue,
        };

        let n_atoms = atoms.len();
        global_attrs[[mol_idx, 0]] = n_atoms as f64;

        let mut local_adj: Vec<Vec<usize>> = vec![vec![]; n_atoms];

        for (local_idx, atom) in atoms.iter().enumerate() {
            let mut flat_idx: i64 = 0;
            let mut stride: i64 = 1;
            for (f_idx, fname) in feature_names.iter().enumerate().rev() {
                let val = extract_feature(atom, fname, atom_to_idx)?;
                flat_idx += val * stride;
                stride *= feature_bins[f_idx] as i64;
            }
            all_feature_indices.push(flat_idx);
            all_batch.push(mol_idx as i64);

            if use_chirality {
                let tag: i8 = match &atom.kind {
                    AtomKind::Bracket { configuration, .. } => match configuration {
                        Some(Configuration::TH1) => 1,
                        Some(Configuration::TH2) => 2,
                        _ => 0,
                    },
                    _ => 0,
                };
                all_chiral_tags.push(tag);
            }

            for bond in &atom.bonds {
                let target = bond.tid;
                if local_idx < target {
                    let w = if use_bond_types {
                        match bond.kind {
                            BondKind::Double => 1.0 + bond_residual_weight,
                            BondKind::Triple => 1.0 + 2.0 * bond_residual_weight,
                            BondKind::Aromatic => 1.0 + 1.5 * bond_residual_weight,
                            BondKind::Elided if atom.is_aromatic() && atoms[target].is_aromatic() => {
                                1.0 + 1.5 * bond_residual_weight
                            }
                            _ => 1.0,
                        }
                    } else {
                        1.0
                    };

                    all_srcs.push(node_offset + local_idx as i64);
                    all_dsts.push(node_offset + target as i64);
                    all_weights.push(w);

                    all_srcs.push(node_offset + target as i64);
                    all_dsts.push(node_offset + local_idx as i64);
                    all_weights.push(w);

                    local_adj[local_idx].push(target);
                    local_adj[target].push(local_idx);
                }
            }
        }

        if compute_diameter {
            global_attrs[[mol_idx, 1]] = compute_mol_diameter(n_atoms, &local_adj) as f64;
        }

        node_offset += n_atoms as i64;
    }

    let n_edges = all_srcs.len();
    let edge_index = if n_edges > 0 {
        let mut ei = Array2::zeros((2, n_edges));
        for e in 0..n_edges {
            ei[[0, e]] = all_srcs[e];
            ei[[1, e]] = all_dsts[e];
        }
        ei
    } else {
        Array2::zeros((2, 0))
    };

    let weight_opt = if use_bond_types {
        Some(Array1::from_vec(all_weights))
    } else {
        None
    };

    let chiral_opt = if use_chirality {
        Some(Array1::from_vec(all_chiral_tags))
    } else {
        None
    };

    Ok((
        Array1::from_vec(all_feature_indices),
        edge_index,
        Array1::from_vec(all_batch),
        num_graphs,
        weight_opt,
        chiral_opt,
        global_attrs,
    ))
}

// ---------------------------------------------------------------------------
// 4. PyO3 Module Bindings
// ---------------------------------------------------------------------------

#[pyfunction]
#[pyo3(signature = (codebook, feature_indices, edge_index, batch_indices, num_graphs, depth, normalize, edge_weights=None, chiral_tags=None, chirality_residual_weight=0.25))]
fn encode_batch_rs<'py>(
    py: Python<'py>,
    codebook: PyReadonlyArray2<'py, f64>,
    feature_indices: PyReadonlyArray1<'py, i64>,
    edge_index: PyReadonlyArray2<'py, i64>,
    batch_indices: PyReadonlyArray1<'py, i64>,
    num_graphs: usize,
    depth: usize,
    normalize: bool,
    edge_weights: Option<PyReadonlyArray1<'py, f64>>,
    chiral_tags: Option<PyReadonlyArray1<'py, i8>>,
    chirality_residual_weight: f64,
) -> (Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>) {
    let codebook = codebook.to_owned_array();
    let feature_indices = feature_indices.to_owned_array();
    let edge_index = edge_index.to_owned_array();
    let batch_indices = batch_indices.to_owned_array();

    let ew_opt = edge_weights.map(|w| w.to_owned_array());
    let ct_opt = chiral_tags.map(|t| t.to_owned_array());

    let (graph_emb, node_terms) = py.allow_threads(|| {
        encode_batch_inner(
            &codebook,
            &feature_indices,
            &edge_index,
            &batch_indices,
            num_graphs,
            depth,
            normalize,
            ew_opt.as_ref(),
            ct_opt.as_ref(),
            chirality_residual_weight,
        )
    });

    (graph_emb.into_pyarray_bound(py), node_terms.into_pyarray_bound(py))
}

#[pyfunction]
#[pyo3(signature = (smiles_list, atom_to_idx, feature_names, feature_bins, use_bond_types=false, bond_residual_weight=0.2, use_chirality=false, compute_diameter=false))]
fn prepare_batch_rs<'py>(
    py: Python<'py>,
    smiles_list: Vec<String>,
    atom_to_idx: HashMap<String, usize>,
    feature_names: Vec<String>,
    feature_bins: Vec<usize>,
    use_bond_types: bool,
    bond_residual_weight: f64,
    use_chirality: bool,
    compute_diameter: bool,
) -> PyResult<(
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray2<i64>>,
    Bound<'py, PyArray1<i64>>,
    usize,
    Option<Bound<'py, PyArray1<f64>>>,
    Option<Bound<'py, PyArray1<i8>>>,
    Bound<'py, PyArray2<f64>>,
)> {
    let (feat_idx, edge_idx, batch_idx, num_graphs, weights, chirals, attrs) = py
        .allow_threads(|| {
            prepare_batch_inner(
                &smiles_list,
                &atom_to_idx,
                &feature_names,
                &feature_bins,
                use_bond_types,
                bond_residual_weight,
                use_chirality,
                compute_diameter,
            )
        })
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e))?;

    let py_weights = weights.map(|w| w.into_pyarray_bound(py));
    let py_chirals = chirals.map(|c| c.into_pyarray_bound(py));

    Ok((
        feat_idx.into_pyarray_bound(py),
        edge_idx.into_pyarray_bound(py),
        batch_idx.into_pyarray_bound(py),
        num_graphs,
        py_weights,
        py_chirals,
        attrs.into_pyarray_bound(py),
    ))
}

#[pymodule]
fn advanced_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(encode_batch_rs, m)?)?;
    m.add_function(wrap_pyfunction!(prepare_batch_rs, m)?)?;
    Ok(())
}