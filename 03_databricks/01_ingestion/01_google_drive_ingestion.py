# Databricks notebook source
drive_files = {
    "warehouse_sop.txt": "https://drive.google.com/file/d/1VN8A0VYGdvXeJlyrgJK3pOCU_CaihWwd/view?usp=drive_link",
    "transportation_guidelines.txt": "https://drive.google.com/file/d/1DQLeP5tLGmBVvrAq60F6yfpTlkUgT3Z-/view?usp=drive_link",
    "supplier_agreement.txt": "https://drive.google.com/file/d/1tUqq1NJdLXm1ayUiHvo37U3rFkRYv8F-/view?usp=drive_link",
    "shipment_escalation_procedure.txt": "https://drive.google.com/file/d/1VdJ-kCy1yFadR_Aw_EWisZPUGAJUzqI3/view?usp=drive_link",
    "delivery_policy.txt": "https://drive.google.com/file/d/10HBAtCh1m5NKvXUda9xZdu9dHwFYHzPa/view?usp=drive_link" 
}


# COMMAND ----------

# MAGIC %pip install gdown

# COMMAND ----------

import gdown
import os

destination = "/Volumes/logistics_catalog/bronze/policy_documents"

for filename, url in drive_files.items():

    output_path = os.path.join(destination, filename)

    result = gdown.download(
        url=url,
        output=output_path,
        quiet=False
    )

    if result:
        print(f"Successfully uploaded: {filename}")
    else:
        print(f"Download failed: {filename}")

# COMMAND ----------

display(dbutils.fs.ls(
    "/Volumes/logistics_catalog/bronze/policy_documents"
))

# COMMAND ----------

