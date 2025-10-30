# ----------------------- IMPORTS & SETUP ----------------------
import requests
import re
import shutil
from tqdm import tqdm

API_key_elsevier = ''  #API key from elsevier
API_key_springer = ''#API key from springer


# ----------------------- SPLIT PUBLISHERS----------------------
# File path to read the lists from
file_path = 'Llama-Stress/academic_papers.txt'

# Initialize empty lists for Springer and Elsevier papers
list_springer = []
list_elsevier = []

# Read the file and populate the lists
with open(file_path, 'r') as file:
    lines = file.readlines()
    
    # Determine which list to add to
    current_list = None
    for line in lines:
        line = line.strip()
        
        if line == 'Springer Papers:':
            current_list = list_springer
        elif line == 'Elsevier Papers:':
            current_list = list_elsevier
        elif line:  # Only add non-empty lines
            if current_list is not None:
                current_list.append(line)

# Output the lists to verify
print('Springer Papers:', list_springer)
print('Elsevier Papers:', list_elsevier)


def is_complete(article):
    if "<xocs:rawtext>" or '/full-text' in article:
        return True
    return False

def elsevier_download(doi, wrong_dois):
    # get the article
    url = f"https://api.elsevier.com/content/article/doi/{doi}?APIKey={API_key_elsevier}"
    headers = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/80.0.3987.163 Safari/537.36"
    }
    
    # Send HTTP GET request
    response = requests.get(url,headers = headers)
    response.raise_for_status()  # Raise an exception for HTTP errors
    article = response.text 
    #check can be download
    if is_complete(article):
        doi_final = doi.replace('/','_')
        with open(f'StressDatasetV2/XML/{doi_final}.xml', 'w', encoding='utf-8') as file:
#         with open(f'{doi_final}.xml', 'w', encoding='utf-8') as file:
            file.write(article)
    else:
        wrong_dois.append(doi) 
    
def springer_download(doi, wrong_dois):
    # get the article 
    url = f"https://spdi.public.springernature.app/xmldata/jats?q=doi:{doi}&api_key={API_key_springer}/cambridge-api"
    headers = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/80.0.3987.163 Safari/537.36"
    }

    # Send HTTP GET request
    response = requests.get(url,headers = headers)
    response.raise_for_status()  # Raise an exception for HTTP errors
    article = response.text 

    #check can be download
    doi_final = doi.replace('/','_')
    try:
        with open(f'StressDatasetV2/XML/{doi_final}.xml', 'w', encoding='utf-8') as file:
       	    file.write(article)
    except:
	    wrong_dois.append(doi) 


def Downloading_papers_XML(dois,):
    wrong_dois = []
    count = 0
    for doi in tqdm(dois):
        try:      
            pre = doi.split('/')[0]
            if pre in list_elsevier:
                elsevier_download(doi, wrong_dois)
                
            if pre in list_springer:
                springer_download(doi, wrong_dois)  
                
        except requests.RequestException as e:
                wrong_dois.append(doi) 
                count +=1 
                if count == 10: 
                    print('Too much error')
                    break
                continue  
                
    return wrong_dois   

# ----------------------- MAIN ----------------------
AllRecords = pd.read_json('PJ data/Final Codebase/Processed Records/AllRecords.json')
dois_list = AllRecords['DOI'].value_counts()
Downloading_papers_XML(dois_list.index)