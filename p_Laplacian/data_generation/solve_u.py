import numpy as np
import os
import dolfin as df
import multiprocessing
import contextlib
import sys
import time
from tqdm import tqdm

# Configuration
RESOLUTION = 64
P_VALUE = 2.5
NUM_PROCESSES = 8 

# Dynamic path resolution
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_FILE = os.path.join(CURRENT_DIR, "../data/source_only.npz")
OUTPUT_FILE = os.path.join(CURRENT_DIR, "../data/dataset.npz")

@contextlib.contextmanager
def suppress_output():
    """Suppress FEniCS low-level C++ outputs for a clean terminal."""
    with open(os.devnull, 'w') as fnull:
        old_stdout, old_stderr = sys.stdout, sys.stderr
        try:
            sys.stdout, sys.stderr = fnull, fnull
            yield
        finally:
            sys.stdout, sys.stderr = old_stdout, old_stderr

def solve_single_case(args):
    index, f_numpy, resolution, p_val = args
    try:
        df.set_log_level(df.LogLevel.CRITICAL)
        
        mesh = df.UnitCubeMesh(resolution - 1, resolution - 1, resolution - 1)
        V = df.FunctionSpace(mesh, "CG", 1)
        bc = df.DirichletBC(V, df.Constant(0.0), "on_boundary")
        
        f = df.Function(V)
        dof_coords = V.tabulate_dof_coordinates()
        ijk = np.floor(dof_coords * (resolution - 1) + 0.5).astype(int)
        ijk = np.clip(ijk, 0, resolution - 1)
        f.vector()[:] = f_numpy[ijk[:, 0], ijk[:, 1], ijk[:, 2]]
        
        u = df.Function(V)
        v = df.TestFunction(V)
        epsilon = 1e-5
        
        F = df.inner(
            (df.dot(df.grad(u), df.grad(u)) + epsilon)**((p_val - 2) / 2) * df.grad(u),
            df.grad(v)
        ) * df.dx - f * v * df.dx
        
        J = df.derivative(F, u)
        problem = df.NonlinearVariationalProblem(F, u, bc, J)
        solver = df.NonlinearVariationalSolver(problem)
        prm = solver.parameters
        
        try:
            prm['newton_solver']['linear_solver'] = 'cg'
            prm['newton_solver']['preconditioner'] = 'hypre_euclid'
            prm['newton_solver']['error_on_nonconvergence'] = True
            prm['newton_solver']['maximum_iterations'] = 50
            prm['newton_solver']['absolute_tolerance'] = 1e-6
            prm['newton_solver']['relative_tolerance'] = 1e-5
            
            with suppress_output():
                solver.solve()
        except RuntimeError:
            prm['newton_solver']['linear_solver'] = 'mumps'
            del prm['newton_solver']['preconditioner']
            
            with suppress_output():
                solver.solve()
        
        u_values = u.vector().get_local()
        u_grid = np.zeros((resolution, resolution, resolution), dtype=np.float32)
        u_grid[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = u_values
        
        return index, u_grid

    except Exception:
        return index, None

if __name__ == "__main__":
    if not os.path.exists(INPUT_FILE):
        print(f"[Error] Source file not found: {INPUT_FILE}")
        print("Please run generate_f_smooth.py first.")
        sys.exit(1)
        
    print("[Ground Truth Solver] Initializing FEniCS multiprocess solver...")
    print(f"Input: {os.path.abspath(INPUT_FILE)}")
    
    data = np.load(INPUT_FILE)
    f_train = data['f_train']
    f_test = data['f_test']
    
    N_TEST = len(f_test)
    print(f"Training Set (Unsupervised, no GT required): {len(f_train)}")
    print(f"Test Set (Evaluating GT): {N_TEST}")
    
    tasks = [(i, f_test[i], RESOLUTION, P_VALUE) for i in range(N_TEST)]
    u_test_results = [None] * N_TEST
    
    start_time = time.time()
    
    print(f"[Ground Truth Solver] Executing {N_TEST} tasks across {NUM_PROCESSES} cores...")
    with multiprocessing.Pool(processes=NUM_PROCESSES) as pool:
        for index, u_sol in tqdm(pool.imap_unordered(solve_single_case, tasks), total=N_TEST, desc="Solving PDEs"):
            if u_sol is not None:
                u_test_results[index] = u_sol
            else:
                print(f"\n[Warning] Convergence failed for sample {index}. Filling with zeros.")
                u_test_results[index] = np.zeros((RESOLUTION, RESOLUTION, RESOLUTION), dtype=np.float32)
    
    u_test = np.array(u_test_results)
    
    np.savez_compressed(OUTPUT_FILE, f_train=f_train, f_test=f_test, u_test=u_test)
    
    elapsed = (time.time() - start_time) / 60
    print(f"[Ground Truth Solver] Completed successfully in {elapsed:.2f} minutes.")
    print(f"[Ground Truth Solver] Final dataset generated at: {os.path.abspath(OUTPUT_FILE)}")