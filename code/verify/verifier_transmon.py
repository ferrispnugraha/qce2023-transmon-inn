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
Define the fixed parameters based on Qiskit Metal's Transmon Pocket
in um
"""

# pad_width
# pocket_height
pad_height_um = 90
pocket_width_um = 650
pad_gap_um = 30
inductor_width_um = 20

# Connecting pad properties
c_pad_height_um = 30
# c_pad_width_um
# c_pad_gap_um
c_pad_cpw_shift_um = 5
c_pad_cpw_extent_um = 25

c_cpw_extend_um = 100
c_pocket_extent_um = 5
c_pocket_rise_um = 65

"""
Functions
"""

# draw in Qiskit Metal


def create_circuit(design, gui, param_list):
    # clean up
    design.delete_all_components()

    # Create Transmon Pocket
    pad_width_um = param_list[0]
    pocket_height_um = param_list[1]
    c_pad_width_um = param_list[2]
    c_pad_gap_um = param_list[3]

    options = dict(
        pad_width=f"{pad_width_um} um",
        pocket_height=f"{pocket_height_um}um",
        pad_height=f"{pad_height_um}um",
        pocket_width=f"{pocket_width_um}um",
        pad_gap=f"{pad_gap_um}um",
        inductor_width=f"{inductor_width_um}um",
        connection_pads=dict(  # pin connecotrs
            a=dict(
                loc_W=+1,
                loc_H=+1,
                pad_height=f"{c_pad_height_um}um",
                pad_width=f"{c_pad_width_um}um",
                pad_gap=f"{c_pad_gap_um}um",
                pad_cpw_shift=f"{c_pad_cpw_shift_um}um",
                pad_cpw_extent=f"{c_pad_cpw_extent_um}um",
                cpw_extend=f"{c_cpw_extend_um}um",
                pocket_extent=f"{c_pocket_extent_um}um",
                pocket_rise=f"{c_pocket_rise_um}um",
            ),
            b=dict(
                loc_W=-1,
                loc_H=+1,
                pad_height=f"{c_pad_height_um}um",
                pad_width=f"{c_pad_width_um}um",
                pad_gap=f"{c_pad_gap_um}um",
                pad_cpw_shift=f"{c_pad_cpw_shift_um}um",
                pad_cpw_extent=f"{c_pad_cpw_extent_um}um",
                cpw_extend=f"{c_cpw_extend_um}um",
                pocket_extent=f"{c_pocket_extent_um}um",
                pocket_rise=f"{c_pocket_rise_um}um",
            ),
            c=dict(
                loc_W=+1,
                loc_H=-1,
                pad_height=f"{c_pad_height_um}um",
                pad_width=f"{c_pad_width_um}um",
                pad_gap=f"{c_pad_gap_um}um",
                pad_cpw_shift=f"{c_pad_cpw_shift_um}um",
                pad_cpw_extent=f"{c_pad_cpw_extent_um}um",
                cpw_extend=f"{c_cpw_extend_um}um",
                pocket_extent=f"{c_pocket_extent_um}um",
                pocket_rise=f"{c_pocket_rise_um}um",
            ),
            readout=dict(
                loc_W=-1,
                loc_H=-1,
                pad_height=f"{c_pad_height_um}um",
                pad_width=f"{c_pad_width_um}um",
                pad_gap=f"{c_pad_gap_um}um",
                pad_cpw_shift=f"{c_pad_cpw_shift_um}um",
                pad_cpw_extent=f"{c_pad_cpw_extent_um}um",
                cpw_extend=f"{c_cpw_extend_um}um",
                pocket_extent=f"{c_pocket_extent_um}um",
                pocket_rise=f"{c_pocket_rise_um}um",
            ),
        ),
    )

    q1 = TransmonPocket(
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
        open_terminations=[(name, "a"), (name, "b"), (name, "c"), (name, "readout")],
    )
    cmat = c1.sim.capacitance_matrix
    return cmat.to_numpy()


# perform LOM
# Adapted from qiskit_metal.analyses.quantization.lumped_capacitive, LOM 2.0, and SCQubits
# TODO: Remember to modify plot_t1_effective_vs_paramvals, plot_t2_effective_vs_paramvals
# Set output as fig, axes, noise_vals
def perform_LOM(cmat_np):
    col_index = row_index = [
        "a_pad",
        "b_pad",
        "c_pad",
        "gnd_main",
        "pad_bot",
        "pad_top",
        "readout_pad",
    ]
    cmat_df = pd.DataFrame(cmat_np, index=row_index, columns=col_index)
    print(cmat_df)

    option = dict(
        cap_mat=cmat_df,
        ind_dict={("pad_bot", "pad_top"): 12},
        jj_dict={("pad_bot", "pad_top"): "j1"},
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
    filein = "intermed\\INN_inverse_forward_transmon_3112.csv"
    fileout = "intermed\\INN_inverse_forward_transmon_3112_LOM.csv"

    header_out_dim = [
        "pad_width_um",
        "pocket_height_um",
        "c_pad_width_um",
        "c_pad_gap_um",
        "fQ",
        "fQ_pred",
        "fQ_LOM",
    ]
    header_out = header_out_dim
    csv_helper.csv_init(fileout, header_out)

    print("Initialize Qiskit Metal...")
    design = metal.designs.DesignPlanar()
    gui = metal.MetalGUI(design)


    from qiskit_metal.qlibrary.qubits.transmon_pocket import (
        TransmonPocket,
    )

    TransmonPocket.get_template_options(design)["hfss_mesh_kw_jj"] = 5e-6
    print(TransmonPocket.get_template_options(design))

    # size of filein
    row_count = csv_helper.row_count(filein)
    print("row_count = ", row_count)

    for i in trange(row_count):
        param_list = csv_helper.read_row(filein, i)
        param_dim_list = param_list[:-2]  # exclude fQ and fQ_pred

        design, gui = create_circuit(design, gui, param_dim_list)

        cmat = extract_CMat(design)
        print(cmat)

        lom_output = perform_LOM(cmat)
        fq_lom_output = lom_output[0]  # take fQ_lom

        row_out = param_list + [fq_lom_output]
        csv_helper.csv_append(fileout, row_out)
