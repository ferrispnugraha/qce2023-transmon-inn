import pandas as pd

if __name__ == '__main__':
    filename = "intermed/MLP Inverse_starmon_3114_LOM_final"
    filecsv = filename + ".csv"
    df = pd.read_csv(filecsv)
    df_fq = df['fQ']
    df_fq_lom = df['fQ_LOM']
    # mape = (df_fq_lom - df_fq).abs().mean() / df_fq.mean() * 100
    mse = ((df_fq_lom - df_fq) ** 2).mean()
    # max_mape = ((df_fq_lom - df_fq).abs()/ df_fq).max() * 100
    ape = (df_fq_lom - df_fq).abs() / df_fq
    mape = ape.mean() * 100
    max_mape = ape.max() * 100
    std_mape = ape.std() * 100

    # write mape and mse to txt file
    with open(filename+".txt", "w") as f:
        f.write("size = " + str(ape.shape) + "\n")
        f.write("mse = " + str(mse) + "\n")
        f.write("mape = " + str(mape) + "%\n")
        f.write("max_mape = " + str(max_mape) + "%\n")
        f.write("std_mape = " + str(std_mape) + "%\n")