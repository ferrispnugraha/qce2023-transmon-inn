import csv_helper
import qiskit_metal as metal
from qiskit_metal.analyses.quantization import LOManalysis
from qiskit_metal.analyses.quantization.lom_core_analysis import (
    CompositeSystem,
    Cell,
    Subsystem,
)
from tqdm import trange
import pandas as pd
import numpy as np
import scqubits as scq
import matplotlib
import matplotlib.pyplot as plt

matplotlib.use("Agg")  # disable plotting

"""
Pay attention to the TODOs
"""

"""
Define the fixed parameters based on Qiskit Metal's Star Qubit
in um
"""

# radius
# center_radius
# gap_couplers
connector_length = 10
# trap_offset
junc_h = 10

"""
Functions
"""

# draw in Qiskit Metal


def create_circuit(design, gui, param_list):
    # clean up
    design.delete_all_components()

    # Create Starmon
    radius_um = param_list[0]
    center_radius_um = param_list[1]
    gap_couplers_um = param_list[2]
    trap_offset_um = param_list[3]

    options = dict(
        radius=f"{radius_um}um",
        center_radius=f"{center_radius_um}um",
        gap_couplers=f"{gap_couplers_um}um",
        gap_readout=f"{gap_couplers_um}um",  # same size
        connector_length=f"{connector_length}um",
        trap_offset=f"{trap_offset_um}um",
        junc_h=f"{junc_h}um",
    )

    q1 = StarQubit(
        design, "Q1", options=dict(pos_x="+0.0mm", pos_y="+0.0mm", **options)
    )
    gui.rebuild()
    gui.zoom_on_components(["Q1"])
    gui.highlight_components(["Q1"])

    return design, gui


# capacitance matrix with q3d
def extract_CMat(design, name="Q1"):
    c1 = LOManalysis(design, "q3d")
    c1.sim.run(
        components=[name],
        open_terminations=[
            (name, "pin_cpl1"),
            (name, "pin_cpl2"),
            (name, "pin_cpl3"),
            (name, "pin_cpl4"),
            (name, "pin_rdout"),
        ],
    )
    cmat = c1.sim.capacitance_matrix
    return cmat.to_numpy()


# perform LOM
# Adapted from qiskit_metal.analyses.quantization.lumped_capacitive, LOM 2.0, and SCQubits
# TODO: Remember to modify plot_t1_effective_vs_paramvals, plot_t2_effective_vs_paramvals
# in scqubits/scqubits/core/noise.py
# Set output as fig, axes, noise_vals
def perform_LOM(cmat_np):

    # remember for starmon, we need to adjust the order of the capacitance matrix
    # 1 -> 6
    # 2 -> 1
    # 3 -> 2
    # 4 -> 3
    # 5 -> 4
    # 6 -> 7
    # 7 -> 5

    # col_index = row_index = [
    #     "cpl1_Q1",
    #     "cpl2_Q1",
    #     "cpl3_Q1",
    #     "cpl4_Q1",
    #     "gnd_main",
    #     "circle_inner_Q1",
    #     "rdout",
    # ]

    col_index = row_index = [
        "circle_inner_Q1",
        "cpl1_Q1",
        "cpl2_Q1",
        "cpl3_Q1",
        "cpl4_Q1",
        "rdout",
        "gnd_main",
    ]
    cmat_df = pd.DataFrame(cmat_np, index=row_index, columns=col_index)
    print(cmat_df)

    option = dict(
        cap_mat = cmat_df,
        ind_dict = {('circle_inner_Q1', 'gnd_main'): 12}, #nH
        jj_dict = {('circle_inner_Q1', 'gnd_main'):'j1'},
    )

    cell_1 = Cell(option)
    transmon = Subsystem(
        name="transmon",
        sys_type="TRANSMON",
        nodes=["j1"],
        q_opts={"ncut": 11, "truncated_dim": 10},
    )

    cs = CompositeSystem(subsystems=[transmon], cells=[cell_1], grd_node="gnd_main")

    cg = cs.circuitGraph()

    hilbertspace = cs.create_hilbertspace()
    hilbertspace = cs.add_interaction()

    hamiltonian_results = cs.hamiltonian_results(hilbertspace, evals_count=10)
    # diagonal of chi matrices is anharmonicity
    fQ = hamiltonian_results["fQ_in_Ghz"]["transmon"]
    alpha = hamiltonian_results["chi_in_MHz"][0][0]

    cs.compute_gs()

    params = transmon.h_params
    EJ = params["j1"]["EJ"]
    EC = params["j1"]["EC"]

    qubit = hilbertspace.subsys_list[0]

    def update_hilbertspace(param_val):
        qubit.ng = param_val

    param_name = "charge ng"
    param_vals = np.linspace(-1, 1, 101)

    sweep = scq.ParameterSweep(
        paramvals_by_name={param_name: param_vals},
        evals_count=10,
        hilbertspace=hilbertspace,
        subsys_update_info={param_name: [qubit]},
        update_hilbertspace=update_hilbertspace,
    )

    _, _, noise_vals_t1 = qubit.plot_t1_effective_vs_paramvals(
        param_name="ng", param_vals=param_vals
    )

    T1_eff = np.mean(noise_vals_t1)
    T1_eff_std = np.std(noise_vals_t1)
    unit = scq.get_units_time_label(scq.get_units())

    qubit.plot_coherence_vs_paramvals(param_name="ng", param_vals=param_vals)

    _, _, noise_vals_t2 = qubit.plot_t2_effective_vs_paramvals(
        param_name="ng", param_vals=param_vals
    )

    T2_eff = np.mean(noise_vals_t2)
    T2_eff_std = np.std(noise_vals_t2)
    unit = scq.get_units_time_label(scq.get_units())

    return [fQ, alpha, EC, T1_eff / 1000, T2_eff / 1000]


if __name__ == "__main__":
    filein = "intermed\\INN_inverse_forward_starmon_3112.csv"
    fileout = "intermed\\INN_inverse_forward_starmon_3112_LOM.csv"

    header_out_dim = [
        "radius_um",
        "center_radius_um",
        "gap_couplers_um",
        "trap_offset_um",
        "fQ",
        "fQ_pred",
        "fQ_LOM",
    ]
    header_out = header_out_dim
    csv_helper.csv_init(fileout, header_out)

    print("Initialize Qiskit Metal...")
    design = metal.designs.DesignPlanar()
    gui = metal.MetalGUI(design)

    """
    TODO: Please add 

    # add outermost circle to prevent shorting with gnd plane
    circle_outmost = draw.Point(0, 0).buffer(1.2*(p.radius + p.connector_length), 
                                                resolution=int(p.resolution),
                                                cap_style=getattr(CAP_STYLE, p.cap_style))
    ring = draw.subtract(circle_outmost, circle_outer)
    circle_outer = draw.union(circle_outer, ring)
    
    in star_qubit.py, line 455 to avoid short circuit
    """

    from qiskit_metal.qlibrary.qubits.star_qubit import (
        StarQubit,
    )

    StarQubit.get_template_options(design)["hfss_mesh_kw_jj"] = 5e-6
    print(StarQubit.get_template_options(design))

    # size of filein
    row_count = csv_helper.row_count(filein)
    print("row_count = ", row_count)

    for i in trange(row_count):
        param_list = csv_helper.read_row(filein, i)
        param_dim_list = param_list[:-2]  # exclude fQ and fQ_pred
        print(param_dim_list)

        design, gui = create_circuit(design, gui, param_dim_list)

        cmat = extract_CMat(design)
        print(cmat)

        lom_output = perform_LOM(cmat)
        fq_lom_output = lom_output[0]  # take fQ_lom

        row_out = param_list + [fq_lom_output]
        csv_helper.csv_append(fileout, row_out)
