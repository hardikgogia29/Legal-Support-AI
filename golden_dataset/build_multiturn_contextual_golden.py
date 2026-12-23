#!/usr/bin/env python3
"""Build and strictly verify a multi-turn, cross-document Contextual Precision
& Contextual Recall golden dataset from the 10 real Supreme Court payloads
in data/payloads/.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List

ROOT = Path(r"C:\Users\harsi\.gemini\antigravity\scratch\legal-evidence-audit-swarm")
PAYLOAD_DIR = ROOT / "data" / "payloads"
OUT_DIR = ROOT / "golden_dataset"
OUT_JSONL = OUT_DIR / "multiturn_contextual_golden.jsonl"
OUT_MANIFEST = OUT_DIR / "multiturn_contextual_golden.manifest.json"


def norm(s: str) -> str:
    """Whitespace-normalize text for exact substring verification."""
    return re.sub(r"\s+", " ", s).strip()


def load_payloads() -> Dict[str, str]:
    docs: Dict[str, str] = {}
    for p in sorted(PAYLOAD_DIR.glob("*.json")):
        with open(p, encoding="utf-8") as f:
            d = json.load(f)
        docs[d["doc_id"]] = norm(d["content"])
    if len(docs) != 10:
        raise RuntimeError(f"Expected 10 payloads, found {len(docs)}")
    return docs


def extract_span(docs: Dict[str, str], doc_id: str, start_anchor: str, min_len: int = 80, max_len: int = 240) -> str:
    """Extract a clean verbatim span starting at start_anchor from doc_id."""
    text = docs[doc_id]
    idx = text.find(start_anchor)
    if idx == -1:
        raise ValueError(f"Anchor not found in {doc_id}: {start_anchor!r}")
    snippet = text[idx : idx + max_len]
    # Try to end cleanly at a sentence boundary / period / semicolon within [min_len, max_len]
    for sep in [". ", " – ", "; "]:
        pos = snippet.rfind(sep, min_len, max_len)
        if pos != -1:
            return snippet[: pos + (1 if sep == ". " else 0)].strip()
    # Fall back to last space
    sp = snippet.rfind(" ", min_len, max_len)
    return (snippet[:sp] if sp != -1 else snippet).strip()


def build_records(docs: Dict[str, str]) -> List[dict]:
    g = lambda doc_id, anchor, mn=80, mx=250: extract_span(docs, doc_id, anchor, mn, mx)

    D_MATHEW = "DOC_2023_10_1083_1090_EN"
    D_MAMTA = "DOC_2023_10_1133_1138_EN"
    D_GURSEWAK = "DOC_2023_10_1139_1146_EN"
    D_TEESTA = "DOC_2023_10_1147_1154_EN"
    D_DHEERAJ = "DOC_2023_10_126_132_EN"
    D_IDBI = "DOC_2024_10_1371_1380_EN"
    D_NEERAJ = "DOC_2024_10_1475_1482_EN"
    D_ISD = "DOC_2024_10_1503_1512_EN"
    D_ATUL = "DOC_2024_10_150_153_EN"
    D_SHYAM = "DOC_2024_10_1726_1735_EN"

    records: List[dict] = [
        # --- 1. MATHEW ALEXANDER (2023 INSC 621) ---
        {
            "id": "MT_CTX_001",
            "doc_ids": [D_MATHEW],
            "domain": "criminal_procedure",
            "turns": [
                {
                    "turn": 1,
                    "query": "In Mathew Alexander v. Mohammed Shafi, why did the respondent invoke Section 482 CrPC and what did the Kerala High Court do?",
                    "expected_context_spans": [
                        g(D_MATHEW, "Being aggrieved by the said final report, Respondent No.1 herein filed a petition under Section 482"),
                        g(D_MATHEW, "The High Court, by the impugned judgment dated 31.03.2022, has allowed the petition"),
                    ],
                },
                {
                    "turn": 2,
                    "query": "How did the Supreme Court evaluate the High Court's approach to quashing that final report under Section 482 CrPC?",
                    "expected_context_spans": [
                        g(D_MATHEW, "Opinions expressed by the High Court which are in the nature of findings while considering the correctness"),
                    ],
                },
            ],
            "expected_facts": [
                "Respondent No. 1 filed a petition under Section 482 CrPC seeking quashing of the final report dated 29.11.2019 two years after its filing.",
                "The final report concluded the incident was an unavoidable accident not attributable to negligence on the part of the appellant's son.",
                "The Supreme Court set aside the High Court order dated 31.03.2022, holding that expressing findings while quashing the final report was not a correct and proper approach.",
            ],
            "distractor_doc_ids": [D_IDBI, D_ATUL],
        },
        {
            "id": "MT_CTX_002",
            "doc_ids": [D_MATHEW],
            "domain": "criminal_ipc",
            "turns": [
                {
                    "turn": 1,
                    "query": "What IPC sections were registered in the FIR in Mathew Alexander, and why did the criminal proceedings against the driver abate?",
                    "expected_context_spans": [
                        g(D_MATHEW, "FIR against the appellant’s son u/s. 279 and 304 A"),
                        g(D_MATHEW, "Death of appellant’s son and five others travelling in the car"),
                    ],
                },
                {
                    "turn": 2,
                    "query": "What standard of proof did the Supreme Court say applies to related motor accident compensation petitions, and how does the final report affect them?",
                    "expected_context_spans": [
                        g(D_MATHEW, "Motor accident matter has to be considered on the basis of preponderance of the possibilities"),
                        g(D_MATHEW, "Opinion in the final report that the incident was an unavoidable accident"),
                    ],
                },
            ],
            "expected_facts": [
                "The FIR against the appellant's son was registered under IPC Sections 279 and 304A, which abated upon his death in the collision.",
                "Motor accident compensation claims must be adjudicated on preponderance of possibilities, not proof beyond reasonable doubt.",
                "The police final report's opinion that the collision was an unavoidable accident would not bind or have a bearing on the claim petitions.",
            ],
            "distractor_doc_ids": [D_ISD, D_MAMTA],
        },
        # --- 2. MAMTA DEVI (2023 INSC 566) ---
        {
            "id": "MT_CTX_003",
            "doc_ids": [D_MAMTA],
            "domain": "labor_compensation",
            "turns": [
                {
                    "turn": 1,
                    "query": "In Mamta Devi v. Reliance General Insurance, what compensation did the Deputy Labour Commissioner award and on what ground did the High Court invalidate it?",
                    "expected_context_spans": [
                        g(D_MAMTA, "Deputy Labour Commissioner- cum-Commissioner for Workmen Compensation awarded Rs.4,31,671/-"),
                        g(D_MAMTA, "High Court held that the award itself was without jurisdiction on the ground"),
                    ],
                },
                {
                    "turn": 2,
                    "query": "Why did the Supreme Court hold that the claim was not a 'contested claim' under the Section 20 notification of the Workmen's Compensation Act, 1923?",
                    "expected_context_spans": [
                        g(D_MAMTA, "Employer had clearly admitted the averments made in the claim petition"),
                        g(D_MAMTA, "Insurer of the offending vehicle- first respondent having filed the written statement"),
                    ],
                },
            ],
            "expected_facts": [
                "The Commissioner awarded Rs. 4,31,671 with interest at 6% p.a. to the deceased truck driver's family.",
                "The High Court ruled the award lacked jurisdiction because of a notification embargo under Section 20(1) & (2) for 'contested matters'.",
                "The Supreme Court held there was no contest because the employer admitted the averments and the insurer did not cross-examine the appellants or their witnesses.",
            ],
            "distractor_doc_ids": [D_TEESTA, D_NEERAJ],
        },
        {
            "id": "MT_CTX_004",
            "doc_ids": [D_MAMTA],
            "domain": "labor_compensation",
            "turns": [
                {
                    "turn": 1,
                    "query": "Who were the claimants in Mamta Devi, and what was the deceased's employment relationship with the second respondent?",
                    "expected_context_spans": [
                        g(D_MAMTA, "Deceased who was employed by the second respondent as truck driver"),
                    ],
                },
                {
                    "turn": 2,
                    "query": "Does merely filing a written statement by the insurer turn a Workmen's Compensation proceeding into a contested claim under Section 20?",
                    "expected_context_spans": [
                        g(D_MAMTA, "There was no contest– Insurer of the offending vehicle"),
                    ],
                },
            ],
            "expected_facts": [
                "The deceased was employed as a truck driver by the second respondent and died in a road accident.",
                "The claimants were the deceased's wife, son, and parents.",
                "Merely filing a written statement without cross-examining the claimants' witnesses does not establish a contested claim under Section 20.",
            ],
            "distractor_doc_ids": [D_SHYAM, D_ISD],
        },
        # --- 3. L/NK GURSEWAK SINGH (2023 INSC 648) ---
        {
            "id": "MT_CTX_005",
            "doc_ids": [D_GURSEWAK],
            "domain": "criminal_ipc",
            "turns": [
                {
                    "turn": 1,
                    "query": "What offence and sentence were originally imposed by the court martial on Lance Naik Gursewak Singh?",
                    "expected_context_spans": [
                        g(D_GURSEWAK, "Appellant convicted by the court martial for the offence punishable u/s. 302 rw s. 69"),
                    ],
                },
                {
                    "turn": 2,
                    "query": "Which IPC exception and punishment provision did the Supreme Court apply instead, and why?",
                    "expected_context_spans": [
                        g(D_GURSEWAK, "Penal Code, 1860: s. 304 Part I, s 300 exception 4"),
                        g(D_GURSEWAK, "There was no premeditation on the part of the appellant"),
                    ],
                },
            ],
            "expected_facts": [
                "The court martial convicted the appellant under IPC Section 302 read with Section 69 of the Army Act and sentenced him to life imprisonment.",
                "The incident arose out of an altercation over seniority after consuming liquor, with no premeditation.",
                "The Supreme Court invoked Section 300 Exception 4 and downgraded the conviction to culpable homicide not amounting to murder under Section 304 Part I.",
            ],
            "distractor_doc_ids": [D_DHEERAJ, D_ATUL],
        },
        {
            "id": "MT_CTX_006",
            "doc_ids": [D_GURSEWAK],
            "domain": "criminal_ipc",
            "turns": [
                {
                    "turn": 1,
                    "query": "Describe the sequence of events involving the weapon during the altercation in Gursewak Singh.",
                    "expected_context_spans": [
                        g(D_GURSEWAK, "Appellant snatched the rifle from the hands of the victim and fired one bullet"),
                    ],
                },
                {
                    "turn": 2,
                    "query": "Why did the Supreme Court consider the firing of a single bullet and the seniority dispute decisive in evaluating premeditation?",
                    "expected_context_spans": [
                        g(D_GURSEWAK, "There was a sudden fight between the appellant and the deceased over the issue of seniority"),
                    ],
                },
            ],
            "expected_facts": [
                "Both the appellant and the victim were Lance Naiks in the Indian Army.",
                "During a sudden fight over seniority, the appellant snatched the rifle from the victim and fired a single bullet.",
                "The Court held there was no premeditation on the appellant's part.",
            ],
            "distractor_doc_ids": [D_IDBI, D_MAMTA],
        },
        # --- 4. TEESTA ATUL SETALVAD (2023 INSC 637) ---
        {
            "id": "MT_CTX_007",
            "doc_ids": [D_TEESTA],
            "domain": "criminal_ipc",
            "turns": [
                {
                    "turn": 1,
                    "query": "What IPC sections were involved in Teesta Atul Setalvad v. State of Gujarat, and what was her bail status before the High Court order?",
                    "expected_context_spans": [
                        g(D_TEESTA, "Penal Code, 1860 – ss.468, 469, 471, 194, 211, 218 and 120B"),
                        g(D_TEESTA, "Appellant was on interim bail on account of order dtd. 02.09.2022"),
                    ],
                },
                {
                    "turn": 2,
                    "query": "Why did the Supreme Court hold that the High Court erred in directing her to surrender immediately?",
                    "expected_context_spans": [
                        g(D_TEESTA, "There was no alarming urgency to direct the appellant to surrender immediately"),
                        g(D_TEESTA, "The considerations which were available when the order dtd.02.09.2022 was passed"),
                    ],
                },
            ],
            "expected_facts": [
                "The case involved IPC Sections 468, 469, 471, 194, 211, 218, and 120B.",
                "The appellant was already on interim bail under the Supreme Court's order dated 02.09.2022.",
                "The Supreme Court held there was no alarming urgency to order immediate surrender because the earlier considerations still applied.",
            ],
            "distractor_doc_ids": [D_NEERAJ, D_DHEERAJ],
        },
        {
            "id": "MT_CTX_008",
            "doc_ids": [D_TEESTA],
            "domain": "criminal_procedure",
            "turns": [
                {
                    "turn": 1,
                    "query": "What role did the nature of the evidence and filing of the charge-sheet play in the Supreme Court granting bail in Teesta Atul Setalvad?",
                    "expected_context_spans": [
                        g(D_TEESTA, "Most of the evidence in the present case are documentary evidence already in possession"),
                    ],
                },
                {
                    "turn": 2,
                    "query": "What bail conditions concerning witnesses were imposed by the Supreme Court when quashing the High Court order?",
                    "expected_context_spans": [
                        g(D_TEESTA, "Appellant would not make any attempt to influence the witnesses"),
                    ],
                },
            ],
            "expected_facts": [
                "Most evidence in the case was documentary and already in possession of the Investigating Agency, and the charge-sheet had been filed.",
                "The Supreme Court quashed and set aside the High Court order denying bail.",
                "The appellant was directed not to attempt to influence witnesses and to remain away from them.",
            ],
            "distractor_doc_ids": [D_ISD, D_ATUL],
        },
        # --- 5. DHEERAJ SINGH (2023 INSC 594) ---
        {
            "id": "MT_CTX_009",
            "doc_ids": [D_DHEERAJ],
            "domain": "civil_procedure",
            "turns": [
                {
                    "turn": 1,
                    "query": "Under Order 41 Rule 22 CPC in Dheeraj Singh v. Greater Noida Authority, what did the appellants file and how did the High Court treat it?",
                    "expected_context_spans": [
                        g(D_DHEERAJ, "Cross objections filed by the appellants for enhancement of compensation"),
                        g(D_DHEERAJ, "While, the High Court gave a detailed analysis of all other issues raised in the appeal"),
                    ],
                },
                {
                    "turn": 2,
                    "query": "What remedy did the Supreme Court order after finding the cross objections were omitted from consideration?",
                    "expected_context_spans": [
                        g(D_DHEERAJ, "Since such an obligation was not discharged while passing the judgment in appeal"),
                    ],
                },
            ],
            "expected_facts": [
                "The appellants filed cross objections under CPC Order 41 Rule 22 seeking enhancement of compensation.",
                "The High Court analyzed other appeal issues but gave no discussion or mention to the cross objections.",
                "The Supreme Court remanded the matter to the High Court for fresh adjudication of the cross objections.",
            ],
            "distractor_doc_ids": [D_GURSEWAK, D_NEERAJ],
        },
        {
            "id": "MT_CTX_010",
            "doc_ids": [D_DHEERAJ],
            "domain": "civil_procedure",
            "turns": [
                {
                    "turn": 1,
                    "query": "When a decree is partly in favour of and partly against a respondent, what two remedies exist within Order 41 Rule 22 CPC according to Dheeraj Singh?",
                    "expected_context_spans": [
                        g(D_DHEERAJ, "two remedies within Order 41 Rule 22 remain with the respondent"),
                    ],
                },
                {
                    "turn": 2,
                    "query": "What third independent remedy in law did the Court distinguish from cross objections?",
                    "expected_context_spans": [
                        g(D_DHEERAJ, "The third remedy in law is the right to file a cross appeal within the limitation period", 80, 190),
                    ],
                },
            ],
            "expected_facts": [
                "Under Order 41 Rule 22 CPC, a respondent facing a partly adverse decree may (i) file cross objections and (ii) support the decree in whole.",
                "A third separate remedy is filing a cross appeal within the prescribed limitation period, independent of the other party's appeal.",
            ],
            "distractor_doc_ids": [D_TEESTA, D_SHYAM],
        },
        # --- 6. IDBI BANK LTD. (2024 INSC 780) ---
        {
            "id": "MT_CTX_011",
            "doc_ids": [D_IDBI],
            "domain": "corporate_banking",
            "turns": [
                {
                    "turn": 1,
                    "query": "In IDBI Bank Ltd. v. Ramswaroop Daliya, is the period to deposit the balance auction consideration under Rule 9(4) of the Security Interest (Enforcement) Rules, 2002 absolute?",
                    "expected_context_spans": [
                        g(D_IDBI, "The period to deposit the balance sale consideration under r.9(4) is not absolute/sacrosanct"),
                    ],
                },
                {
                    "turn": 2,
                    "query": "When does Rule 9(4) actually come into play, and who did the Court find was at fault in this auction?",
                    "expected_context_spans": [
                        g(D_IDBI, "r.9(4) will only come into play when there is default on part of the party"),
                        g(D_IDBI, "Respondents were always ready and willing to deposit the balance auction amount"),
                    ],
                },
            ],
            "expected_facts": [
                "The deposit period under Rule 9(4) of the Security Interest (Enforcement) Rules, 2002 is not absolute and is extendable with the parties' consent in writing.",
                "Rule 9(4) applies only when the auction purchaser defaults, not where the default lies with the bank/auctioneer.",
                "The respondents were ready and willing to pay, and the bank had no record justifying non-acceptance within 15 days.",
            ],
            "distractor_doc_ids": [D_GURSEWAK, D_ATUL],
        },
        {
            "id": "MT_CTX_012",
            "doc_ids": [D_IDBI],
            "domain": "corporate_banking",
            "turns": [
                {
                    "turn": 1,
                    "query": "Why did IDBI Bank argue it could withhold the sale certificate based on a CBI complaint and an ED advisory dated 08.06.2018?",
                    "expected_context_spans": [
                        g(D_IDBI, "there was no specific direction either of the CBI or the ED not to confirm the auction sale"),
                        g(D_IDBI, "It is worth noticing that even the advisory of ED dated 08.06.2018 is not material"),
                    ],
                },
                {
                    "turn": 2,
                    "query": "What did the Supreme Court hold regarding the bank's unilateral cancellation of the confirmed auction sale?",
                    "expected_context_spans": [
                        g(D_IDBI, "of the auction sale without any notice or opportunity of hearing"),
                    ],
                },
            ],
            "expected_facts": [
                "Neither the CBI nor the ED issued any specific direction restraining confirmation of the auction or issuance of the sale certificate; the only rider was keeping original documents in safe custody.",
                "The ED advisory dated 08.06.2018 came well after the 15-day period from 10.04.2018 expired on 25.04.2018.",
                "Unilateral cancellation without notice or hearing violated principles of natural justice and was illegal.",
            ],
            "distractor_doc_ids": [D_MATHEW, D_MAMTA],
        },
        # --- 7. NEERAJ SUD (2024 INSC 825) ---
        {
            "id": "MT_CTX_013",
            "doc_ids": [D_NEERAJ],
            "domain": "medical_tort",
            "turns": [
                {
                    "turn": 1,
                    "query": "In Neeraj Sud v. Jaswinder Singh, what surgical procedure was performed on the minor complainant and how did the State Commission and NCDRC disagree?",
                    "expected_context_spans": [
                        g(D_NEERAJ, "Son was diagnosed of congenital disorder in his left eye (PTOSIS)"),
                        g(D_NEERAJ, "The State Commission, upon examination of the records, concluded that the complainants failed"),
                    ],
                },
                {
                    "turn": 2,
                    "query": "What findings led the Supreme Court to reverse the NCDRC's negligence holding against the doctor?",
                    "expected_context_spans": [
                        g(D_NEERAJ, "It is found that doctor was a competent and a skilled doctor possessing requisite qualification"),
                    ],
                },
            ],
            "expected_facts": [
                "The minor complainant underwent surgery for congenital PTOSIS in his left eye.",
                "The State Commission found no medical negligence, whereas the NCDRC reversed and awarded compensation.",
                "The Supreme Court held the doctor was competent, qualified, followed the accepted mode of practice, and no overt negligent act or omission was established.",
            ],
            "distractor_doc_ids": [D_ISD, D_DHEERAJ],
        },
        {
            "id": "MT_CTX_014",
            "doc_ids": [D_NEERAJ],
            "domain": "medical_tort",
            "turns": [
                {
                    "turn": 1,
                    "query": "Which landmark Indian and English medical negligence precedents are cited in Neeraj Sud?",
                    "expected_context_spans": [
                        g(D_NEERAJ, "Jacob Mathews v. State of Punjab and Another"),
                    ],
                },
                {
                    "turn": 2,
                    "query": "How did the complainants frame the allegation against the doctor regarding the post-surgery outcome?",
                    "expected_context_spans": [
                        g(D_NEERAJ, "It was alleged that surgery was performed in a negligent manner"),
                    ],
                },
            ],
            "expected_facts": [
                "The judgment cites Jacob Mathews v. State of Punjab (2005) 6 SCC 1 and Bolam v. Friern Hospital Management Committee (1957) 1 WLR 582.",
                "The complainants alleged that the surgery was performed negligently and that the eye further deteriorated post-surgery.",
            ],
            "distractor_doc_ids": [D_TEESTA, D_IDBI],
        },
        # --- 8. INTERNATIONAL SEAPORT DREDGING (2024 INSC 827) ---
        {
            "id": "MT_CTX_015",
            "doc_ids": [D_ISD],
            "domain": "arbitration_commercial",
            "turns": [
                {
                    "turn": 1,
                    "query": "What interest rates and Section 33 proceedings occurred in International Seaport Dredging v. Kamarajar Port Limited?",
                    "expected_context_spans": [
                        g(D_ISD, "Arbitral award passed directing the respondent to pay the appellant certain sum with 9% interest"),
                        g(D_ISD, "Both parties filed applications under Section 33 of the Arbitration and Conciliation Act"),
                    ],
                },
                {
                    "turn": 2,
                    "query": "Why did the appellant challenge the High Court's stay order under Section 36 requiring only a bank guarantee?",
                    "expected_context_spans": [
                        g(D_ISD, "since the award operates as a money decree under Section 36 of the Arbitration Act"),
                    ],
                },
            ],
            "expected_facts": [
                "The arbitral award directed payment with 9% interest, increasing to 12% p.a. if unpaid within three months, plus costs.",
                "Both parties filed applications under Section 33 for correction/additional awards; the respondent's was dismissed while the appellant's was partially allowed.",
                "The appellant argued that because an arbitral award operates as a money decree under Section 36, merely furnishing a bank guarantee instead of depositing the amount was unjustified.",
            ],
            "distractor_doc_ids": [D_ATUL, D_SHYAM],
        },
        {
            "id": "MT_CTX_016",
            "doc_ids": [D_ISD],
            "domain": "arbitration_commercial",
            "turns": [
                {
                    "turn": 1,
                    "query": "What was the core issue for consideration before the Supreme Court in International Seaport Dredging?",
                    "expected_context_spans": [
                        g(D_ISD, "Matter pertains to the correctness of the order passed by the High Court granting stay"),
                    ],
                },
                {
                    "turn": 2,
                    "query": "Which sections of the Arbitration and Conciliation Act, 1996 governed the challenge and stay of enforcement of the award?",
                    "expected_context_spans": [
                        g(D_ISD, "Arbitration and Conciliation Act 1996 – ss.36, 34 – Arbitral award – Stay on enforcement"),
                    ],
                },
            ],
            "expected_facts": [
                "The core issue was the correctness of the High Court's conditional stay on execution of the arbitral award against furnishing a bank guarantee.",
                "The dispute engaged Sections 33, 34, and 36 of the Arbitration and Conciliation Act, 1996.",
            ],
            "distractor_doc_ids": [D_MATHEW, D_MAMTA],
        },
        # --- 9. ATUL KUMAR (2024 INSC 749) ---
        {
            "id": "MT_CTX_017",
            "doc_ids": [D_ATUL],
            "domain": "constitutional_education",
            "turns": [
                {
                    "turn": 1,
                    "query": "Why did Atul Kumar lose his allotted IIT seat despite being a Scheduled Caste category candidate who completed formalities?",
                    "expected_context_spans": [
                        g(D_ATUL, "Matter pertains to Schedule caste category student who lost his admission to IIT"),
                    ],
                },
                {
                    "turn": 2,
                    "query": "What portal evidence demonstrated his earnest efforts, and what constitutional power did the Supreme Court invoke to restore his seat?",
                    "expected_context_spans": [
                        g(D_ATUL, "Petitioner logged in as many as on six occasions and uploaded the documents"),
                        g(D_ATUL, "The power of this Court under Article 142 of the Constitution to do substantial justice"),
                    ],
                },
            ],
            "expected_facts": [
                "Atul Kumar, a Scheduled Caste candidate allotted Electrical Engineering at IIT Dhanbad, missed the online admission fee payment of Rs. 17,500 by a few minutes.",
                "He logged in six times and uploaded the required documents, proving earnest effort.",
                "The Supreme Court exercised Article 142 of the Constitution to direct his admission to IIT Dhanbad.",
            ],
            "distractor_doc_ids": [D_IDBI, D_GURSEWAK],
        },
        {
            "id": "MT_CTX_018",
            "doc_ids": [D_ATUL],
            "domain": "constitutional_education",
            "turns": [
                {
                    "turn": 1,
                    "query": "Which specific IIT campus and engineering branch did the Supreme Court direct Atul Kumar to be admitted into?",
                    "expected_context_spans": [
                        g(D_ATUL, "We accordingly order and direct that the petitioner should be granted admission to IIT Dhanbad"),
                    ],
                },
                {
                    "turn": 2,
                    "query": "What reasoning did the Court give regarding whether the petitioner lacked intent or ability to pay the Rs. 17,500 fee?",
                    "expected_context_spans": [
                        g(D_ATUL, "No conceivable reason why the petitioner would not have done so if he had the wherewithal"),
                    ],
                },
            ],
            "expected_facts": [
                "The Court ordered admission to the Electrical Engineering branch at IIT Dhanbad.",
                "It observed there was no conceivable reason the student would not have paid Rs. 17,500 had he possessed the wherewithal at that moment.",
            ],
            "distractor_doc_ids": [D_SHYAM, D_TEESTA],
        },
        # --- 10. SHYAM NARAYAN RAM (2024 INSC 800) ---
        {
            "id": "MT_CTX_019",
            "doc_ids": [D_SHYAM],
            "domain": "criminal_evidence",
            "turns": [
                {
                    "turn": 1,
                    "query": "In Shyam Narayan Ram v. State of U.P., why did the High Court remand the criminal appeals to the Trial Court?",
                    "expected_context_spans": [
                        g(D_SHYAM, "Accused did not get a fair trial as their counsel had admitted the genuineness of documents"),
                    ],
                },
                {
                    "turn": 2,
                    "query": "What did the Supreme Court find about the defence counsel's repeated admission of prosecution documents under Section 294 CrPC?",
                    "expected_context_spans": [
                        g(D_SHYAM, "It is not for any error or oversight of defence counsel that they had admitted the genuineness"),
                        g(D_SHYAM, "repeatedly confirmed their stand of admitting the genuineness of the documents"),
                    ],
                },
            ],
            "expected_facts": [
                "The High Court remanded the matter believing the accused lacked a fair trial because defence counsel admitted prosecution documents and dispensed with formal proof.",
                "The Supreme Court held this was not an oversight: defence counsel repeatedly confirmed the admission and opposed recalling formal witnesses in 2005 and 2019.",
                "Allowing the remand would render Section 294 CrPC redundant and otiose.",
            ],
            "distractor_doc_ids": [D_ATUL, D_NEERAJ],
        },
        {
            "id": "MT_CTX_020",
            "doc_ids": [D_SHYAM],
            "domain": "criminal_evidence",
            "turns": [
                {
                    "turn": 1,
                    "query": "How did the Supreme Court distinguish Munna Pandey v. State of Bihar (2023) in Shyam Narayan Ram?",
                    "expected_context_spans": [
                        g(D_SHYAM, "differentiated Munna Pandey vs. State of Bihar (2023) SCC OnLine SC 1103"),
                    ],
                },
                {
                    "turn": 2,
                    "query": "What final procedural directions did the Supreme Court issue regarding the criminal appeals and the convicted private respondents?",
                    "expected_context_spans": [
                        g(D_SHYAM, "Considering the fact that the incident is of 1998, we request the High Court to make an endeavour"),
                        g(D_SHYAM, "The private respondents in all the three appeals who stand convicted under the order of the Trial Court"),
                    ],
                },
            ],
            "expected_facts": [
                "Munna Pandey v. State of Bihar concerned fair trial issues and not the application of Section 294 CrPC.",
                "The incident dates back to 1998; the Supreme Court restored the criminal appeals to the High Court for fresh decision on merits.",
                "The convicted private respondents were directed to surrender within six weeks before the Trial Court.",
            ],
            "distractor_doc_ids": [D_ISD, D_MAMTA],
        },
        # --- CROSS-DOCUMENT RECORDS (MT_CTX_021 to MT_CTX_030) ---
        {
            "id": "MT_CTX_021",
            "doc_ids": [D_DHEERAJ, D_SHYAM],
            "domain": "cross_document_procedure",
            "turns": [
                {
                    "turn": 1,
                    "query": "Compare how the Supreme Court treated appellate remand in Dheeraj Singh (civil appeal) versus Shyam Narayan Ram (criminal appeal).",
                    "expected_context_spans": [
                        g(D_DHEERAJ, "Since such an obligation was not discharged while passing the judgment in appeal"),
                        g(D_SHYAM, "Supreme Court held, Hon’ble High Court fell in error by remanding matter back to Trial Court", 80, 125),
                    ],
                },
                {
                    "turn": 2,
                    "query": "What specific procedural duty or statutory provision drove the opposite outcomes in those two remand decisions?",
                    "expected_context_spans": [
                        g(D_DHEERAJ, "as per O.41, r.22, cross objections have all the trappings of a regular appeal"),
                        g(D_SHYAM, "if the judgment of the High Court is allowed to stand, it would render the provisions of section 294 CrPC redundant"),
                    ],
                },
            ],
            "expected_facts": [
                "In Dheeraj Singh, the Supreme Court ordered remand to the High Court because the High Court failed to adjudicate cross objections under CPC Order 41 Rule 22.",
                "In Shyam Narayan Ram, the Supreme Court set aside the High Court's remand to the Trial Court because it would nullify valid admissions under CrPC Section 294.",
            ],
            "distractor_doc_ids": [D_ATUL, D_NEERAJ],
        },
        {
            "id": "MT_CTX_022",
            "doc_ids": [D_MATHEW, D_TEESTA],
            "domain": "cross_document_procedure",
            "turns": [
                {
                    "turn": 1,
                    "query": "Compare the role of the police investigation/charge-sheet stage in Mathew Alexander and Teesta Atul Setalvad.",
                    "expected_context_spans": [
                        g(D_MATHEW, "Submission of the final report by police that the incident was an unavoidable accident"),
                        g(D_TEESTA, "Most of the evidence in the present case are documentary evidence already in possession"),
                    ],
                },
                {
                    "turn": 2,
                    "query": "In both cases, why did the Supreme Court overturn the High Court's impugned criminal order?",
                    "expected_context_spans": [
                        g(D_MATHEW, "Opinions expressed by the High Court which are in the nature of findings while considering the correctness"),
                        g(D_TEESTA, "There was no alarming urgency to direct the appellant to surrender immediately"),
                    ],
                },
            ],
            "expected_facts": [
                "In Mathew Alexander, the police submitted a final report calling the accident unavoidable, and the High Court erred by expressing findings while quashing it under Section 482 CrPC.",
                "In Teesta Atul Setalvad, the charge-sheet was already filed with documentary evidence in agency possession, and the High Court erred in ordering immediate surrender when interim bail considerations persisted.",
            ],
            "distractor_doc_ids": [D_IDBI, D_ISD],
        },
        {
            "id": "MT_CTX_023",
            "doc_ids": [D_MATHEW, D_GURSEWAK],
            "domain": "cross_document_regime",
            "turns": [
                {
                    "turn": 1,
                    "query": "Contrast the IPC homicide provisions and mens rea/fault analysis in Mathew Alexander versus Gursewak Singh.",
                    "expected_context_spans": [
                        g(D_MATHEW, "FIR against the appellant’s son u/s. 279 and 304 A"),
                        g(D_GURSEWAK, "Penal Code, 1860: s. 304 Part I, s 300 exception 4"),
                    ],
                },
                {
                    "turn": 2,
                    "query": "How did the distinction between rash/negligent driving and a sudden unpremeditated fight shape the outcome in each appeal?",
                    "expected_context_spans": [
                        g(D_MATHEW, "It was stated in the final report that the incident was an unavoidable accident"),
                        g(D_GURSEWAK, "There was no premeditation on the part of the appellant"),
                    ],
                },
            ],
            "expected_facts": [
                "Mathew Alexander involved IPC Sections 279 and 304A (rash and negligent driving), where charges abated on death and the final report called the crash unavoidable.",
                "Gursewak Singh involved IPC Section 302 read with Section 69 Army Act, reduced to Section 304 Part I via Section 300 Exception 4 due to a sudden fight without premeditation.",
            ],
            "distractor_doc_ids": [D_ATUL, D_DHEERAJ],
        },
        {
            "id": "MT_CTX_024",
            "doc_ids": [D_TEESTA, D_SHYAM],
            "domain": "cross_document_evidence",
            "turns": [
                {
                    "turn": 1,
                    "query": "How is documentary evidence treated procedurally in Teesta Atul Setalvad (bail stage) compared to Shyam Narayan Ram (trial stage under CrPC s.294)?",
                    "expected_context_spans": [
                        g(D_TEESTA, "Most of the evidence in the present case are documentary evidence already in possession"),
                        g(D_SHYAM, "the genuineness of any document is not disputed, such document may be read in evidence"),
                    ],
                },
                {
                    "turn": 2,
                    "query": "What practical consequence did documentary evidence have on witness handling in each case?",
                    "expected_context_spans": [
                        g(D_TEESTA, "Appellant would not make any attempt to influence the witnesses"),
                        g(D_SHYAM, "exempting them from formal proof"),
                    ],
                },
            ],
            "expected_facts": [
                "In Teesta Atul Setalvad, documentary evidence already in agency possession supported granting bail subject to not influencing witnesses.",
                "In Shyam Narayan Ram, admitting genuineness of prosecution documents under Section 294 CrPC dispensed with formal proof and witness recall.",
            ],
            "distractor_doc_ids": [D_MAMTA, D_ISD],
        },
        {
            "id": "MT_CTX_025",
            "doc_ids": [D_IDBI, D_ATUL],
            "domain": "cross_document_regime",
            "turns": [
                {
                    "turn": 1,
                    "query": "Compare how the Supreme Court approached missed payment deadlines in IDBI Bank (SARFAESI Rule 9(4) auction) and Atul Kumar (IIT admission fee).",
                    "expected_context_spans": [
                        g(D_IDBI, "The period to deposit the balance sale consideration under r.9(4) is not absolute/sacrosanct"),
                        g(D_ATUL, "lost his admission to IIT since he was late in paying the online admission fee of Rs 17,500/-"),
                    ],
                },
                {
                    "turn": 2,
                    "query": "What evidentiary proof of bona fide readiness/effort persuaded the Court in each judgment to grant relief despite expiry of the deadline?",
                    "expected_context_spans": [
                        g(D_IDBI, "Respondents were always ready and willing to deposit the balance auction amount"),
                        g(D_ATUL, "Petitioner logged in as many as on six occasions and uploaded the documents"),
                    ],
                },
            ],
            "expected_facts": [
                "In IDBI Bank, Rule 9(4) deposit time was held extendable by consent and non-fatal because the auction purchasers were ready and willing and the bank was at fault.",
                "In Atul Kumar, missing the Rs. 17,500 fee deadline by minutes was cured under Article 142 because six portal logins and uploaded documents proved earnest effort.",
            ],
            "distractor_doc_ids": [D_GURSEWAK, D_NEERAJ],
        },
        {
            "id": "MT_CTX_026",
            "doc_ids": [D_MATHEW, D_NEERAJ],
            "domain": "cross_document_evidence",
            "turns": [
                {
                    "turn": 1,
                    "query": "Compare the negligence standard and evidentiary burden discussed in Mathew Alexander (motor accident claim) and Neeraj Sud (medical negligence).",
                    "expected_context_spans": [
                        g(D_MATHEW, "Motor accident matter has to be considered on the basis of preponderance of the possibilities"),
                        g(D_NEERAJ, "The State Commission, upon examination of the records, concluded that the complainants failed"),
                    ],
                },
                {
                    "turn": 2,
                    "query": "In Neeraj Sud, why was failure to show an overt negligent act fatal to the claim, whereas in Mathew Alexander the claimants still had to prove negligence on the part of which drivers?",
                    "expected_context_spans": [
                        g(D_NEERAJ, "he had followed the accepted mode of practice in performing the surgery"),
                        g(D_MATHEW, "alleged negligence on the part of the driver of the tanker lorry and pickup van", 80, 120),
                    ],
                },
            ],
            "expected_facts": [
                "In Mathew Alexander, the Supreme Court held motor accident compensation claims use preponderance of possibilities, requiring claimants to establish negligence of the tanker lorry/pickup van drivers.",
                "In Neeraj Sud, the doctor escaped liability because he was qualified, followed accepted practice, and no overt act or omission proving negligence was established.",
            ],
            "distractor_doc_ids": [D_DHEERAJ, D_IDBI],
        },
        {
            "id": "MT_CTX_027",
            "doc_ids": [D_MAMTA, D_NEERAJ],
            "domain": "cross_document_regime",
            "turns": [
                {
                    "turn": 1,
                    "query": "Compare the appellate reversal of statutory/consumer compensation awards in Mamta Devi (Workmen's Compensation) and Neeraj Sud (NCDRC medical negligence).",
                    "expected_context_spans": [
                        g(D_MAMTA, "Deputy Labour Commissioner- cum-Commissioner for Workmen Compensation awarded Rs.4,31,671/-"),
                        g(D_NEERAJ, "However, the NCDRC held appellant-doctor liable for negligence in medical treatment"),
                    ],
                },
                {
                    "turn": 2,
                    "query": "Whose initial factual assessment did the Supreme Court effectively validate in each dispute?",
                    "expected_context_spans": [
                        g(D_MAMTA, "Employer had clearly admitted the averments made in the claim petition"),
                        g(D_NEERAJ, "It is found that doctor was a competent and a skilled doctor possessing requisite qualification"),
                    ],
                },
            ],
            "expected_facts": [
                "In Mamta Devi, the Supreme Court restored the Commissioner's Rs. 4,31,671 award by rejecting the High Court's jurisdictional objection under Section 20.",
                "In Neeraj Sud, the Supreme Court set aside the NCDRC's compensation award, aligning with the State Commission's finding of no negligence.",
            ],
            "distractor_doc_ids": [D_SHYAM, D_GURSEWAK],
        },
        {
            "id": "MT_CTX_028",
            "doc_ids": [D_IDBI, D_ISD],
            "domain": "corporate_banking",
            "turns": [
                {
                    "turn": 1,
                    "query": "Compare the commercial payment/security mechanisms disputed in IDBI Bank (SARFAESI e-auction) and International Seaport Dredging (arbitral award stay).",
                    "expected_context_spans": [
                        g(D_IDBI, "e-auction notice was issued and the e-auction was conducted on 10.04.2018"),
                        g(D_ISD, "granting stay on the execution of the award conditional on the respondent furnishing a bank guarantee"),
                    ],
                },
                {
                    "turn": 2,
                    "query": "Which specific statutory rules or sections governed the conditional enforcement or cancellation dispute in each commercial case?",
                    "expected_context_spans": [
                        g(D_IDBI, "non-deposit of the said amount within the stipulated period would not be fatal within the meaning of sub-Rules (4) and (5) of r.9", 80, 130),
                        g(D_ISD, "since the award operates as a money decree under Section 36 of the Arbitration Act"),
                    ],
                },
            ],
            "expected_facts": [
                "IDBI Bank involved a confirmed SARFAESI e-auction of 10.04.2018 governed by Rule 9(4) and (5) of the Security Interest (Enforcement) Rules, 2002.",
                "International Seaport Dredging involved a conditional stay of an arbitral award treated as a money decree under Section 36 of the Arbitration and Conciliation Act, 1996, via a bank guarantee.",
            ],
            "distractor_doc_ids": [D_TEESTA, D_ATUL],
        },
        {
            "id": "MT_CTX_029",
            "doc_ids": [D_MAMTA, D_DHEERAJ],
            "domain": "cross_document_procedure",
            "turns": [
                {
                    "turn": 1,
                    "query": "Contrast how procedural non-engagement affected the parties in Mamta Devi (no cross-examination by insurer) and Dheeraj Singh (cross objections ignored by High Court).",
                    "expected_context_spans": [
                        g(D_MAMTA, "did not cross examine the appellants and their witnesses"),
                        g(D_DHEERAJ, "the cross objections in specific found no discussion, much less even a mention"),
                    ],
                },
                {
                    "turn": 2,
                    "query": "What compensation-related consequence followed in each Supreme Court judgment?",
                    "expected_context_spans": [
                        g(D_MAMTA, "There was no contest– Insurer of the offending vehicle"),
                        g(D_DHEERAJ, "we are of the considered opinion that the matter is fit for remand to the High Court"),
                    ],
                },
            ],
            "expected_facts": [
                "In Mamta Devi, the insurer's failure to cross-examine witnesses meant the claim was uncontested, preserving the Commissioner's jurisdiction and compensation award.",
                "In Dheeraj Singh, the High Court's failure to consider cross objections for enhanced compensation required remand for fresh adjudication.",
            ],
            "distractor_doc_ids": [D_NEERAJ, D_SHYAM],
        },
        {
            "id": "MT_CTX_030",
            "doc_ids": [D_GURSEWAK, D_TEESTA, D_SHYAM],
            "domain": "cross_document_regime",
            "turns": [
                {
                    "turn": 1,
                    "query": "Across Gursewak Singh, Teesta Atul Setalvad, and Shyam Narayan Ram, identify the distinct stage of criminal adjudication at which the Supreme Court intervened.",
                    "expected_context_spans": [
                        g(D_GURSEWAK, "Appellant convicted by the court martial for the offence punishable u/s. 302 rw s. 69"),
                        g(D_TEESTA, "By the impugned order, High Court rejected the bail application filed by the appellant"),
                        g(D_SHYAM, "restore the criminal appeals before the High Court to be heard and decided afresh"),
                    ],
                },
                {
                    "turn": 2,
                    "query": "What substantive statutory hook (IPC exception, IPC forgery/conspiracy charges, or CrPC evidence admission) drove the Supreme Court's ruling in each case?",
                    "expected_context_spans": [
                        g(D_GURSEWAK, "Penal Code, 1860: s. 304 Part I, s 300 exception 4"),
                        g(D_TEESTA, "Penal Code, 1860 – ss.468, 469, 471, 194, 211, 218 and 120B"),
                        g(D_SHYAM, "the genuineness of any document is not disputed, such document may be read in evidence"),
                    ],
                },
            ],
            "expected_facts": [
                "Gursewak Singh addressed post-conviction sentencing by modifying a court martial life sentence under IPC s.302 r/w s.69 Army Act to s.304 Part I using s.300 Exception 4.",
                "Teesta Atul Setalvad addressed pre-trial/post-chargesheet regular bail involving IPC ss.468, 469, 471, 194, 211, 218, and 120B.",
                "Shyam Narayan Ram addressed appellate remand after conviction, enforcing CrPC s.294 admissions and restoring criminal appeals to the High Court.",
            ],
            "distractor_doc_ids": [D_IDBI, D_ATUL],
        },
    ]
    return records


def verify(records: List[dict], docs: Dict[str, str]) -> dict:
    seen_ids = set()
    covered_docs = Counter()
    domains = Counter()
    total_turns = 0
    total_spans = 0
    verified_spans = 0
    cross_doc_count = 0

    for rec in records:
        rid = rec["id"]
        assert rid not in seen_ids, f"Duplicate ID: {rid}"
        seen_ids.add(rid)

        doc_ids = rec["doc_ids"]
        assert doc_ids, f"{rid}: empty doc_ids"
        for did in doc_ids:
            assert did in docs, f"{rid}: unknown doc_id {did}"
            covered_docs[did] += 1
        if len(doc_ids) > 1:
            cross_doc_count += 1

        distractors = rec["distractor_doc_ids"]
        assert 1 <= len(distractors) <= 2, f"{rid}: expected 1-2 distractors, got {len(distractors)}"
        for d in distractors:
            assert d in docs, f"{rid}: unknown distractor {d}"
            assert d not in doc_ids, f"{rid}: distractor {d} overlaps doc_ids"

        assert rec["expected_facts"], f"{rid}: empty expected_facts"
        domains[rec["domain"]] += 1

        turns = rec["turns"]
        assert len(turns) == 2, f"{rid}: expected 2 turns, got {len(turns)}"
        combined_text = " ".join(docs[d] for d in doc_ids)
        for t_idx, t in enumerate(turns, start=1):
            assert t["turn"] == t_idx, f"{rid}: bad turn index {t['turn']}"
            assert t["query"].strip(), f"{rid}: empty query on turn {t_idx}"
            spans = t["expected_context_spans"]
            assert spans, f"{rid}: empty spans on turn {t_idx}"
            for sp in spans:
                total_spans += 1
                nsp = norm(sp)
                assert len(nsp) >= 20, f"{rid} turn {t_idx}: span < 20 chars: {nsp!r}"
                if any(nsp in docs[d] for d in doc_ids):
                    verified_spans += 1
                else:
                    raise AssertionError(
                        f"{rid} turn {t_idx}: span NOT found in {doc_ids}: {nsp!r}"
                    )
            total_turns += 1

    # Ensure all 10 judgments are covered
    missing = set(docs.keys()) - set(covered_docs.keys())
    assert not missing, f"Uncovered judgments: {missing}"

    return {
        "total_rows": len(records),
        "total_turns": total_turns,
        "cross_document_rows": cross_doc_count,
        "single_document_rows": len(records) - cross_doc_count,
        "total_spans": total_spans,
        "verified_spans": verified_spans,
        "verified_span_rate": round(verified_spans / total_spans, 6),
        "covered_doc_count": len(covered_docs),
        "doc_coverage": dict(sorted(covered_docs.items())),
        "domain_distribution": dict(sorted(domains.items())),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    docs = load_payloads()
    records = build_records(docs)
    stats = verify(records, docs)

    with open(OUT_JSONL, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    raw = OUT_JSONL.read_bytes()
    sha256 = hashlib.sha256(raw).hexdigest()

    manifest = {
        "dataset_name": "multiturn_contextual_golden",
        "output_file": str(OUT_JSONL),
        "sha256": sha256,
        "bytes": len(raw),
        "verification": "PASSED_EXACT_WHITESPACE_NORMALIZED",
        **stats,
    }
    with open(OUT_MANIFEST, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    print("\n--- SAMPLE RECORD (MT_CTX_021) ---")
    sample = next(r for r in records if r["id"] == "MT_CTX_021")
    print(json.dumps(sample, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
