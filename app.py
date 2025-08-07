
import streamlit as st
import pandas as pd
from autolabel.labeling_engine import LabelingEngine
from autolabel.schema import AutolabelDataset
from autolabel.configs import AutolabelConfig

# Hugging Face model config (free model)
HF_MODEL = "mistralai/Mistral-7B-Instruct-v0.1"

st.set_page_config(page_title="Smile Feedback Auto-Labeler", layout="wide")

st.title("🧠 Smile Feedback Auto-Labeler")
st.markdown("Upload your label codes and customer comments to automatically classify and extract sentiment.")

# Upload files
label_file = st.file_uploader("Upload Label Code CSV (label_code + description)", type=["csv"])
comment_file = st.file_uploader("Upload Comments CSV (id, comment)", type=["csv"])

default_prompt = """You are an expert at analyzing customer feedback. Your goal is to correctly classify the comments provided with one or more categories.

You will be provided comments from survey responses from a data file.

Your goal is to correctly classify the comments into one or more of the label_code's provided in the taxonomy. Do not generate any labels that aren't part of the list provided in the label_code file. You are provided with a description for each label_code within the file. When performing classification take the whole comment into account. Return the label directly without any other text.

The dataset is from Smile Insurance, a Swiss digital insurance provider that offers car, home, health, and life insurance products.

For each provided label_code for a comment, extract the sentiment associated with it in the given comment. A provided label_code should always have a corresponding sentiment.
Here are some examples illustrating positive, neutral, and negative sentiments:
'1' (positive): "This is really good", "thank you, great service", "All right", " amazing options"
'0' (neutral): "What is delivering near me", "Can you help me track my order", "I have a friend over for dinner what should I order."
'-1' (negative): "There are no updates on the order page.", "impossible to track my delivery", "I've been waiting over an hour for my order.""""

prompt_input = st.text_area("Prompt", value=default_prompt, height=300)

if st.button("Run Labeling") and label_file and comment_file:
    with st.spinner("Loading and labeling..."):
        # Load CSVs
        df_labels = pd.read_csv(label_file)
        df_data = pd.read_csv(comment_file)
        taxonomy = dict(zip(df_labels["label_code"], df_labels["description"]))

        # Create config in memory
        config_dict = {
            "task": "classification",
            "model": {
                "provider": "huggingface",
                "name": HF_MODEL,
                "temperature": 0.3,
            },
            "prompt": {
                "task_name": "Classify insurance feedback",
                "instruction": prompt_input,
                "labels": list(taxonomy.keys()),
                "label_definitions": taxonomy,
            },
            "data": {
                "input": "comment",
                "output": "label",
                "columns": {
                    "comment": "text",
                },
            }
        }

        # Initialize engine and dataset
        config = AutolabelConfig(config_dict)
        engine = LabelingEngine(config)
        dataset = AutolabelDataset(
            [{"comment": row["comment"], "id": row["id"]} for _, row in df_data.iterrows()]
        )

        # Run labeling
        results = engine.label(dataset)
        results_df = pd.DataFrame(results)

        # Extract and organize outputs
        def parse_output(output):
            parts = [part.strip() for part in output.split(";")]
            labels = []
            sentiments = []
            for part in parts:
                if "(" in part and ")" in part:
                    label, sentiment = part.rsplit("(", 1)
                    labels.append(label.strip())
                    sentiments.append(sentiment.strip(") "))
            return "; ".join(labels), "; ".join(sentiments)

        results_df[["label_codes", "sentiments"]] = results_df["final_answer"].apply(
            lambda x: pd.Series(parse_output(x))
        )

        # Merge with original id
        final_df = pd.concat([df_data["id"], results_df[["label_codes", "sentiments"]]], axis=1)

        st.success("Labeling complete!")
        st.dataframe(final_df)

        # Download
        st.download_button(
            "Download Results as CSV",
            data=final_df.to_csv(index=False).encode("utf-8"),
            file_name="labeled_output.csv",
            mime="text/csv"
        )
