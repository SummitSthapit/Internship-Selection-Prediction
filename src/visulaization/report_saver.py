def save_classifiaction_report(report,filename):
    with open(
        f"outputs/{filename}.txt",
        "w"
    )as file:
        file.write(report)
