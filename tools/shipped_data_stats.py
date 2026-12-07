# Quick statistics of the data shipped in the SGNN repository (read-only)
import sys
import pandas as pd
root = sys.argv[1]
a = pd.read_csv(f"{root}/data/process/address_inOrOut_tx_time_class.csv")
print("address_inOrOut_tx_time_class:", a.shape, list(a.columns))
print("  addr_class counts:", a["addr_class"].value_counts().to_dict())
print("  tx_class counts:", a["tx_class"].value_counts().to_dict())
print("  in_or_out counts:", a["in_or_out"].value_counts().to_dict())
print("  unique addresses:", a["address"].nunique(), " unique txIds:", a["txId"].nunique())
print("  time steps:", a["Time step"].min(), "-", a["Time step"].max())
for name in ["input_sent_value", "output_recevied_value"]:
    j = pd.read_json(f"{root}/data/json/{name}.json", lines=True)
    print(f"{name}.json:", j.shape, list(j.columns), "unique txhash:", j["txhash"].nunique())
    print("  sample address dtype/values:", j.iloc[:2, 1].tolist())
