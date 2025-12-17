import nltk

def download_resources():
    print("Downloading necessary NLTK resources...")
    resources = [
        "punkt",
        "punkt_tab",
        "stopwords",
        "wordnet",
        "maxent_ne_chunker",
        "maxent_ne_chunker_tab"
        "words",
        "averaged_perceptron_tagger",
        "averaged_perceptron_tagger_eng"
    ]
    
    for resource in resources:
        print(f"Fetching {resource}...")
        nltk.download(resource, quiet=True)
    
    print("All NLTK resources downloaded successfully.")

if __name__ == "__main__":
    download_resources()