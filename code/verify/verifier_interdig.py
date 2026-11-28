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
Define the fixed parameters based on Qiskit Metal's Interdigitated Transmon
in um
Same as in planner_main.py
"""

# pad_width
pad_height = 300
# finger_width
# finger_height
finger_space = 50
pad_pos_x = 0
pad_pos_y = 0
# comb_width
comb_space_vert = 50
comb_space_hor = 50
jj_width = 20
cc_space = 50
cc_width = 100
cc_height = 100
cc_topleft_space = 50
cc_topleft_width = 100
cc_topleft_height = 100
cc_topright_space = 50
cc_topright_width = 100
cc_topright_height = 100
rotation_top_pad = 180
inductor_width = 20

"""
Functions
"""

# draw in Qiskit Metal


def create_circuit(design, gui, param_list):
    # clean up
    design.delete_all_components()

    # Create Transmon Interdigitated
    pad_width_um = param_list[0]
    finger_width_um = param_list[1]
    finger_height_um = param_list[2]
    comb_width_um = param_list[3]

    options = dict(
        pad_width=f"{pad_width_um}um",
        pad_height=f"{pad_height}um",
        finger_width=f"{finger_width_um}um",
        finger_height=f"{finger_height_um}um",
        finger_space=f"{finger_space}um",
        pad_pos_x=f"{pad_pos_x}um",
        pad_pos_y=f"{pad_pos_y}um",
        comb_width=f"{comb_width_um}um",
        comb_space_vert=f"{comb_space_vert}um",
        comb_space_hor=f"{comb_space_hor}um",
        jj_width=f"{jj_width}um",
        cc_space=f"{cc_space}um",
        cc_width=f"{cc_width}um",
        cc_height=f"{cc_height}um",
        cc_topleft_space=f"{cc_topleft_space}um",
        cc_topleft_width=f"{cc_topleft_width}um",
        cc_topleft_height=f"{cc_topleft_height}um",
        cc_topright_space=f"{cc_topright_space}um",
        cc_topright_width=f"{cc_topright_width}um",
        cc_topright_height=f"{cc_topright_height}um",
        rotation_top_pad=f"{rotation_top_pad}",
        inductor_width=f"{inductor_width}um",
        connection_pads=dict(
            bus1=dict(loc_W=-1, loc_H=+1, pad_width="50um", pad_height="50um"),
            bus2=dict(loc_W=-1, loc_H=-1, pad_width="50um", pad_height="50um"),
            readout=dict(loc_W=+1, loc_H=-1, pad_width="50um", pad_height="50um"),
        ),
    )

    q1 = TransmonInterdigitated(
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
        open_terminations=[("Q1", "bus1"), ("Q1", "bus2"), ("Q1", "readout")],
    )
    cmat = c1.sim.capacitance_matrix
    return cmat.to_numpy()


# prepare CMat for csv
def CMat_to_csv(cmat_np):
    cmat_flat = cmat_np.flatten()
    C11 = cmat_flat[0]
    C12 = cmat_flat[1]
    C13 = cmat_flat[2]
    C14 = cmat_flat[3]
    C15 = cmat_flat[4]
    C16 = cmat_flat[5]

    C22 = cmat_flat[7]
    C23 = cmat_flat[8]
    C24 = cmat_flat[9]
    C25 = cmat_flat[10]
    C26 = cmat_flat[11]

    C33 = cmat_flat[14]
    C34 = cmat_flat[15]
    C35 = cmat_flat[16]
    C36 = cmat_flat[17]

    C44 = cmat_flat[21]
    C45 = cmat_flat[22]
    C46 = cmat_flat[23]

    C55 = cmat_flat[28]
    C56 = cmat_flat[29]

    C66 = cmat_flat[35]

    return [
        C11,
        C12,
        C13,
        C14,
        C15,
        C16,
        C22,
        C23,
        C24,
        C25,
        C26,
        C33,
        C34,
        C35,
        C36,
        C44,
        C45,
        C46,
        C55,
        C56,
        C66,
    ]


# perform LOM
# Adapted from qiskit_metal.analyses.quantization.lumped_capacitive, LOM 2.0, and SCQubits
# TODO: Remember to modify plot_t1_effective_vs_paramvals, plot_t2_effective_vs_paramvals
# Set output as fig, axes, noise_vals
def perform_LOM(cmat_np):
    col_index = row_index = [
        "bus1_Q1",
        "bus2_Q1",
        "ground_main_plane",
        "pad_bot_Q1",
        "pad_top_Q1",
        "readout_Q1",
    ]
    cmat_df = pd.DataFrame(cmat_np, index=row_index, columns=col_index)
    print(cmat_df)

    option = dict(
        cap_mat=cmat_df,
        ind_dict={("pad_bot_Q1", "pad_top_Q1"): 12},  # nH
        jj_dict={("pad_bot_Q1", "pad_top_Q1"): "j1"},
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
    filein = "intermed\\INN_inverse_forward_interdig_3112.csv"
    fileout = "intermed\\INN_inverse_forward_interdig_3112_LOM.csv"

    header_out_dim = [
        "pad_width_um",
        "finger_width_um",
        "finger_height_um",
        "comb_width_um",
        "fQ",
        "fQ_pred",
        "fQ_LOM"
    ]
    header_out = header_out_dim
    csv_helper.csv_init(fileout, header_out)

    print("Initialize Qiskit Metal...")
    design = metal.designs.DesignPlanar()
    gui = metal.MetalGUI(design)

    """
    TODO: Please add 

    # buffer to each geometry 
    geom1 = draw.buffer(geom1, 0.001)
    geom2 = draw.buffer(geom2, 0.001)
    geom3 = draw.buffer(geom3, 0.001)
    geom4 = draw.buffer(geom4, 0.001) 
    geom5 = draw.buffer(geom5, 0.001)
    geom_pocket = draw.buffer(geom_pocket, 0.001)
    geom_jj = draw.buffer(geom_jj, 0.001) 
    
    in Transmon_Interdigitated.py below line 227, avoid lithographical and floating point errors
    """

    from qiskit_metal.qlibrary.qubits.Transmon_Interdigitated import (
        TransmonInterdigitated,
    )

    TransmonInterdigitated.get_template_options(design)["hfss_mesh_kw_jj"] = 5e-6
    print(TransmonInterdigitated.get_template_options(design))

    # size of filein
    row_count = csv_helper.row_count(filein)
    print("row_count = ", row_count)

    for i in trange(row_count):
        param_list = csv_helper.read_row(filein, i)
        param_dim_list = param_list[:-2] #exclude fQ and fQ_pred

        design, gui = create_circuit(design, gui, param_dim_list)

        cmat = extract_CMat(design)
        print(cmat)

        lom_output = perform_LOM(cmat)
        fq_lom_output = lom_output[0] # take fQ_lom

        row_out = param_list + [fq_lom_output]
        csv_helper.csv_append(fileout, row_out)
