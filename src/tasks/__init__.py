from typing import List, Union

from src.tasks import (
    e3c_2023_ner,
    e3c_2023_crf,
    medexpqa_2024_qa,
    cardioccc_2024_ner,
    pharmaer_2025_ner,
    e3c_2023_re,
    casimedicos_2024_argsimplifylong,
    at_2023_qa,
    medqa_translated_qa,
    medmcqa_translated_qa,
    e3c_revised_ner,
    distemist_ita_ner,
    psynit_2024_ner
)


def get_tasks(tokenizer, tasks: Union[List[str], str] = "all", num_examples_few_shot = 0, is_instructed_model: bool = True):
    all_tasks = {
        "e3c_2023_ner_it_clinicalentites": e3c_2023_ner.E3CNERClinicalEntities,
        "e3c_2023_ner_it_bodyparts": e3c_2023_ner.E3CNERBodyParts,
        "e3c_2023_crf_it_diagnosis": e3c_2023_crf.E3CCRFDiagnosisItalian,
        "e3c_2023_crf_it_history": e3c_2023_crf.E3CCRFHistoryItalian,
        "e3c_2023_crf_it_rml": e3c_2023_crf.E3CCRFRmlItalian,
        "medexpqa_2024_qa_it_basic": medexpqa_2024_qa.MedExpQABasic,
        "medexpqa_2024_qa_it_expertcontext": medexpqa_2024_qa.MedExpQAExpertContext,
        "cardioccc_2024_ner_it_medications": cardioccc_2024_ner.CardioCCC,
        "pharmaer_2025_ner_it_drugs": pharmaer_2025_ner.PharmaERDrug,
        "pharmaer_2025_ner_it_diseases": pharmaer_2025_ner.PharmaERDisease,
        "pharmaer_2025_ner_it_anatomicalparts": pharmaer_2025_ner.PharmaERAnatomical_parts,
        "pharmaer_2025_ner_it_symptoms": pharmaer_2025_ner.PharmaERSymptom,
        "e3c_2023_re_it_pertainsto": e3c_2023_re.E3CREPertainsTo,
        "casimedicos_2024_arglong_it_simply": casimedicos_2024_argsimplifylong.Casimedicos2024,
        "at_2023_qa_it_basic": at_2023_qa.ATQA,
        "medqa_translated_qa_it_basic": medqa_translated_qa.MedQATranslated,
        "medmcqa_translated_qa_it_basic": medmcqa_translated_qa.MedMCQATranslated,
        "e3c_revised_ner_it_clinicalentites": e3c_revised_ner.E3CNERClinicalEntitiesRevised,
        "e3c_revised_ner_it_bodyparts": e3c_revised_ner.E3CNERBodyPartsRevised,
        "distemist_ita_ner_it_diseases": distemist_ita_ner.DistemistITA,
        "psynit_2024_ner_it_cognitivesymptoms": psynit_2024_ner.PsyNitCognitiveSymptoms,
        "psynit_2024_ner_it_neuropsychiatricsymptoms": psynit_2024_ner.PsyNitNeuropsychiatricSymptoms,

    }

    tasks_dict = {}

    if tasks == "all" or tasks == ["all"]:
        tasks = all_tasks.keys()

    for task_name in tasks:
        print('task_name: ', task_name)
        if task_name in all_tasks:
            task_class = all_tasks[task_name]
            dataset, year, task_type, lang, clinical_type = task_name.split("_")
            tasks_dict[task_name] = task_class(
                    train_dataset=f"data/{dataset}_{year}/{task_type}/train_{lang}.jsonl",
                    test_dataset=f"data/{dataset}_{year}/{task_type}/test_{lang}.jsonl",
                    dev_dataset= f"data/{dataset}_{year}/{task_type}/val_{lang}.jsonl",
                    output_path=f"{dataset.upper()}_{year}_{task_type.upper()}_{lang}_{clinical_type}.jsonl",
                    tokenizer=tokenizer,
                    num_examples_few_shot = num_examples_few_shot,
                    is_instructed_model=is_instructed_model
                )

    return tasks_dict
