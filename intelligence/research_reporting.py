"""Deterministic scientific report views generated only from verified evidence."""
import csv
import io

def _text(value):
    text=str(value).replace("\r"," ").replace("\n"," ")
    return "".join("\\"+c if c in "\\*_{}[]()<>#!|~"+chr(96) else c for c in text)

def markdown_report(document):
    lines=["# "+_text(document["title"]),"",
           "Status: "+document["status"]+" · Complete: "+str(document["complete"]).lower(),"",
           "Question: "+_text(document["context"].get("question","")),"",
           "Project: "+document["project_id"],"Run: "+document["run_id"],
           "Plan SHA-256: "+document["plan_sha256"],"Report SHA-256: "+document["report_sha256"],"",
           _text(document["qualification"]),""]
    for section in document["sections"]:
        lines.extend(["## "+section["step"]+" · "+section["tool"],"","Status: "+section["status"],""])
        if section["status"]=="completed":
            evidence=section["evidence"]
            lines.extend(["Evidence job: "+evidence["job_id"],"Output SHA-256: "+section["output_sha256"],"",
                          "| Metric | Value |","|---|---:|"])
            for key,value in sorted(section["metrics"].items()):
                lines.append("| "+_text(key)+" | "+str(value)+" |")
            lines.append("")
            for warning in section["limitations"]:lines.append("- "+_text(warning))
            if section["artifacts"]:
                lines.append("- Recorded artifacts (bytes verified by the existing download endpoints): "+
                             ", ".join(_text(name) for name in section["artifacts"]))
        elif section.get("error"):
            lines.append(_text(section["error"]))
        lines.append("")
    return "\n".join(lines)+"\n"

def csv_report(document):
    out=io.StringIO(newline="")
    writer=csv.writer(out)
    writer.writerow(("run_id","step","tool","status","metric","value","job_id","output_sha256"))
    for section in document["sections"]:
        if section["status"]!="completed":
            writer.writerow((document["run_id"],section["step"],section["tool"],section["status"],"","","",""))
            continue
        for key,value in sorted(section["metrics"].items()):
            writer.writerow((document["run_id"],section["step"],section["tool"],section["status"],
                             key,value,section["evidence"]["job_id"],section["output_sha256"]))
    return out.getvalue()
