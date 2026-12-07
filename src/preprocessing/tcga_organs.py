"""Map MoNuSAC TCGA patient barcodes to organ/study via Tissue Source Site (TSS) codes."""

TSS_TO_ORGAN = {
    # Breast invasive carcinoma (TCGA-BRCA)
    "A2": "Breast", "B6": "Breast", "BH": "Breast", "D8": "Breast",
    "E2": "Breast", "E9": "Breast", "EW": "Breast", "S3": "Breast",
    # Kidney renal clear/papillary cell carcinoma (TCGA-KIRC / TCGA-KIRP)
    "5P": "Kidney", "86": "Kidney", "B9": "Kidney", "DW": "Kidney",
    "EV": "Kidney", "F9": "Kidney", "G7": "Kidney", "MH": "Kidney",
    "P4": "Kidney", "SX": "Kidney", "UZ": "Kidney",
    # Lung adenocarcinoma (TCGA-LUAD)
    "55": "Lung", "69": "Lung", "73": "Lung", "78": "Lung",
    "L4": "Lung", "MP": "Lung",
    # Prostate adenocarcinoma (TCGA-PRAD)
    "EJ": "Prostate", "G9": "Prostate", "J4": "Prostate", "KK": "Prostate",
    "V1": "Prostate", "X4": "Prostate", "YL": "Prostate",
}


def patient_to_organ(patient_id: str) -> str:
    """Return organ name for a TCGA barcode like 'TCGA-55-1594-01Z-00-DX1'."""
    parts = str(patient_id).split("-")
    if len(parts) >= 2 and parts[0] == "TCGA":
        return TSS_TO_ORGAN.get(parts[1], f"Unknown({parts[1]})")
    return "Unknown"
