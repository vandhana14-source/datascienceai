import re
import requests
import pandas as pd
import hashlib

from pathlib import Path
from huggingface_hub import list_datasets, HfApi
from ucimlrepo import list_available_datasets
from core.config import settings

DATASET_DIR = settings.STORAGE_DIR / "datasets"

DATASET_DIR.mkdir(
    parents=True,
    exist_ok=True
)


class DatasetCollection:

    def __init__(self):

        self.storage = DATASET_DIR

        self.session = requests.Session()

        self.session.headers.update({
            "Accept": "application/vnd.github+json",
            "User-Agent": "DatascienceAI"
        })

        self.hf_api = HfApi()

    # =========================================
    # GET USER-SPECIFIC DATASET STORAGE
    # =========================================

    def get_user_storage(self, user_email):

        if not user_email or not isinstance(user_email, str):
            raise ValueError(
                "Authenticated user email is required."
            )

        user_hash = hashlib.sha256(
            user_email.strip().casefold().encode("utf-8")
        ).hexdigest()

        user_dir = (
            self.storage
            / "users"
            / user_hash
        )

        user_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        return user_dir

    # =========================================
    # CALCULATE DATASET FILE HASH
    # =========================================

    def calculate_file_hash(self, file_path):

        file_path = Path(file_path)

        if not file_path.exists():

            raise FileNotFoundError(
                f"Dataset file not found: {file_path}"
            )

        if not file_path.is_file():

            raise ValueError(
                f"Dataset path is not a file: {file_path}"
            )

        sha256 = hashlib.sha256()

        with open(file_path, "rb") as file:

            for chunk in iter(
                lambda: file.read(1024 * 1024),
                b""
            ):

                sha256.update(chunk)

        return sha256.hexdigest()

    # =========================================
    # FIND DUPLICATE DATASETS
    # =========================================

    def find_duplicate_dataset(
        self,
        file_path,
        storage_dir=None
    ):

        file_path = Path(file_path)

        if not file_path.exists():

            raise FileNotFoundError(
                f"Dataset file not found: {file_path}"
            )

        current_hash = self.calculate_file_hash(
            file_path
        )

        # Use the requested storage directory.
        # Default preserves backward compatibility.

        search_dir = (
            Path(storage_dir)
            if storage_dir is not None
            else self.storage
        )

        search_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        duplicates = []

        for existing_file in search_dir.rglob("*"):

            if not existing_file.is_file():
                continue

            if existing_file.resolve() == file_path.resolve():
                continue

            try:

                existing_hash = self.calculate_file_hash(
                    existing_file
                )

                if existing_hash == current_hash:

                    duplicates.append({

                        "filename": existing_file.name,

                        "file_path": str(
                            existing_file.resolve()
                        ),

                        "sha256": existing_hash

                    })

            except (OSError, PermissionError):

                continue

        return {

            "is_duplicate": len(duplicates) > 0,

            "sha256": current_hash,

            "duplicate_count": len(duplicates),

            "duplicates": duplicates

        }


    # =====================================
    # IDENTIFY REQUESTED DATASET DOMAIN
    # =====================================

    def identify_domain(self, prompt):

        prompt = prompt.lower()

        domain_patterns = {
            "iris": [r"\biris\b"],
            "titanic": [r"\btitanic\b"],
            "mnist": [r"\bmnist\b"],
            "cifar": [r"\bcifar\b"],
            "diabetes": [r"\bdiabetes\b"],
            "heart": [r"\bheart disease\b", r"\bheart\b"],
            "student": [r"\bstudent\b"],
            "sales": [r"\bsales\b"],
            "customer": [r"\bcustomer\b"],
            "house": [r"\bhouse\b", r"\bhousing\b"]
        }

        for domain, patterns in domain_patterns.items():

            for pattern in patterns:

                if re.search(pattern, prompt):
                    return domain

        return None

    # =====================================
    # GENERATE SEARCH QUERIES
    # =====================================

    def generate_queries(self, prompt):

        prompt_lower = prompt.lower()

        dataset_patterns = {

            "iris": [
                "iris",
                "iris flower",
                "iris flower species",
                "iris classification",
                "iris dataset"
            ],

            "titanic": [
                "titanic",
                "titanic survival",
                "titanic passenger dataset"
            ],

            "mnist": [
                "mnist",
                "handwritten digits",
                "digit recognition"
            ],

            "cifar": [
                "cifar",
                "cifar10",
                "cifar image classification"
            ],

            "diabetes": [
                "diabetes",
                "diabetes prediction",
                "diabetes patient dataset"
            ],

            "heart": [
                "heart disease",
                "heart disease prediction",
                "cardiovascular dataset"
            ],

            "student": [
                "student performance",
                "student grades",
                "student academic achievement",
                "student exam scores"
            ],

            "sales": [
                "sales dataset",
                "sales forecasting",
                "retail transactions"
            ],

            "customer": [
                "customer dataset",
                "customer segmentation",
                "customer behaviour"
            ],

            "house": [
                "house prices",
                "housing dataset",
                "real estate prices"
            ]
        }

        requested_domain = self.identify_domain(prompt_lower)

        queries = []

        if requested_domain:

            queries.extend(
                dataset_patterns.get(requested_domain, [])
            )

        stop_words = {
            "find", "create", "build", "analyse", "analyze",
            "predict", "prediction", "using", "with", "the",
            "for", "and", "from", "dataset", "datasets",
            "data", "machine", "learning", "model", "models",
            "identify", "compare", "suitable", "perform",
            "evaluate", "performance", "train", "training",
            "multiple", "classification", "regression",
            "accuracy", "results", "their", "that", "this",
            "flower", "species"
        }

        words = re.findall(r"[a-zA-Z0-9]+", prompt_lower)

        keywords = [
            word for word in words
            if word not in stop_words and len(word) > 2
        ]

        if keywords:
            queries.append(" ".join(keywords[:5]))

        return list(dict.fromkeys(queries))[:10]

    # =====================================
    # RELEVANCE SCORE
    # =====================================

    def calculate_relevance(self, name, description, query):

        text = f"{name} {description}".lower()
        keywords = query.lower().split()

        if not keywords:
            return 0

        matches = sum(
            1 for word in keywords if word in text
        )

        return round((matches / len(keywords)) * 100, 2)

    # =====================================
    # HUGGING FACE SEARCH
    # =====================================

    def search_huggingface(self, queries):

        results = []

        for query in queries:

            try:

                datasets = list_datasets(
                    search=query,
                    limit=30
                )

                for dataset in datasets:

                    name = getattr(dataset, "id", "")

                    if not name:
                        continue

                    description = getattr(
                        dataset, "description", ""
                    ) or ""

                    results.append({

                        "name": name,
                        "source": "Hugging Face",
                        "description": description[:500],

                        "url": (
                            f"https://huggingface.co/datasets/{name}"
                        ),

                        "relevance_score": self.calculate_relevance(
                            name, description, query
                        )

                    })

            except Exception as error:

                print(
                    f"Hugging Face error for '{query}': {error}"
                )

        return results

    # =====================================
    # KAGGLE SEARCH
    # =====================================

    def search_kaggle(self, queries):

        results = []

        try:

            from kaggle.api.kaggle_api_extended import KaggleApi

            api = KaggleApi()
            api.authenticate()

        except Exception as error:

            print("Kaggle authentication error:", error)
            return results

        for query in queries:

            try:

                datasets = api.dataset_list(search=query)

                for dataset in datasets[:20]:

                    name = getattr(dataset, "ref", "")

                    if not name:
                        continue

                    description = getattr(
                        dataset, "subtitle", ""
                    ) or ""

                    results.append({

                        "name": name,
                        "source": "Kaggle",
                        "description": description,

                        "url": (
                            f"https://www.kaggle.com/datasets/{name}"
                        ),

                        "relevance_score": self.calculate_relevance(
                            name, description, query
                        )

                    })

            except Exception as error:

                print(
                    f"Kaggle search error for '{query}': {error}"
                )

        return results

    # =================================================
    # UCI SEARCH
    # =================================================

    def search_uci(self, queries):

        results = []

        endpoint = (
            "https://archive.ics.uci.edu/api/datasets/list"
        )

        for query in queries:

            try:

                response = self.session.get(

                    endpoint,

                    params={
                        "filter": "python",
                        "search": query
                    },

                    timeout=30

                )

                response.raise_for_status()

                payload = response.json()

                if payload.get("status") != 200:

                    continue

                datasets = payload.get("data", [])

                for dataset in datasets:

                    name = dataset.get("name", "")

                    dataset_id = dataset.get("id")

                    description = (
                        dataset.get("description", "")
                        or ""
                    )

                    if not name or not dataset_id:

                        continue

                    try:

                        dataset_id = int(dataset_id)

                    except (ValueError, TypeError):

                        continue

                    score = self.calculate_relevance(

                        name,

                        description,

                        query

                    )

                    results.append({

                        "name": name,

                        "source": "UCI",

                        "description": description[:500],

                        "dataset_id": dataset_id,

                        "url": (
                            "https://archive.ics.uci.edu/dataset/"
                            f"{dataset_id}"
                        ),

                        "relevance_score": score

                    })

            except Exception as error:

                print(
                    f"UCI search error for '{query}': {error}"
                )

        return self.remove_duplicates(results)



    # =====================================
    # GITHUB SEARCH
    # =====================================

    def search_github(self, queries):

        results = []

        for query in queries:

            try:

                response = self.session.get(

                    "https://api.github.com/search/repositories",

                    params={
                        "q": f'"{query}" dataset',
                        "sort": "stars",
                        "per_page": 20
                    },

                    timeout=20

                )

                response.raise_for_status()

                repositories = response.json().get("items", [])

                for repository in repositories:

                    name = repository.get("full_name", "")

                    description = (
                        repository.get("description", "") or ""
                    )

                    results.append({

                        "name": name,
                        "source": "GitHub",
                        "description": description,
                        "url": repository.get("html_url", ""),

                        "relevance_score": self.calculate_relevance(
                            name, description, query
                        ),

                        "stars": repository.get(
                            "stargazers_count", 0
                        )

                    })

            except Exception as error:

                print(
                    f"GitHub search error for '{query}': {error}"
                )

        return results
     # ==========================================
    # GITHUB DATASET DOWNLOADER
    # ==========================================

    def download_github_dataset(
        self,
        candidate,
        storage_dir=None
    ):

        from pathlib import Path

        storage_dir = (
            Path(storage_dir)
            if storage_dir is not None
            else self.storage
        )

        storage_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        repo_name = candidate.get("name")

        if not repo_name:

            raise ValueError(
                "GitHub repository name is missing."
            )

        print(
            f"\nInspecting GitHub repository: {repo_name}"
        )

        # ======================================
        # GET REPOSITORY INFORMATION
        # ======================================

        repo_url = (
            f"https://api.github.com/repos/{repo_name}"
        )

        response = self.session.get(
            repo_url,
            timeout=30
        )

        response.raise_for_status()

        repo_data = response.json()

        branch = repo_data.get(
            "default_branch",
            "main"
        )

        # ======================================
        # GET REPOSITORY FILE TREE
        # ======================================

        tree_url = (
            f"https://api.github.com/repos/"
            f"{repo_name}/git/trees/{branch}"
        )

        response = self.session.get(
            tree_url,
            params={"recursive": "1"},
            timeout=30
        )

        response.raise_for_status()

        files = response.json().get("tree", [])

        supported_extensions = {
            ".csv",
            ".xlsx",
            ".xls",
            ".parquet",
            ".json",
            ".jsonl"
        }

        candidates = []

        # ======================================
        # FIND SUPPORTED DATASET FILES
        # ======================================

        for item in files:

            if item.get("type") != "blob":
                continue

            relative_path = item.get("path", "")

            extension = Path(relative_path).suffix.lower()

            size = item.get("size", 0)

            if extension not in supported_extensions:
                continue

            if size <= 0 or size > 100 * 1024 * 1024:
                continue

            filename = Path(relative_path).name.lower()

            if filename.startswith("readme"):
                continue

            score = 0

            if extension == ".csv":
                score += 40

            elif extension in {".xlsx", ".parquet"}:
                score += 30

            elif extension == ".json":
                score += 20

            if any(
                word in filename
                for word in ["data", "dataset", "train"]
            ):
                score += 20

            if any(
                word in relative_path.lower()
                for word in ["dataset", "data"]
            ):
                score += 10

            candidates.append({

                "path": relative_path,

                "size": size,

                "score": score

            })

        if not candidates:

            raise ValueError(
                "No supported dataset files found in GitHub repository."
            )

        candidates.sort(
            key=lambda item: item["score"],
            reverse=True
        )

        # ======================================
        # DOWNLOAD AND VALIDATE
        # ======================================

        errors = []

        for item in candidates[:15]:

            relative_path = item["path"]

            print(
                f"Trying GitHub file: {relative_path}"
            )

            filename = None

            try:

                raw_url = (
                    f"https://raw.githubusercontent.com/"
                    f"{repo_name}/{branch}/{relative_path}"
                )

                response = self.session.get(
                    raw_url,
                    timeout=60
                )

                response.raise_for_status()

                content = response.content

                if not content:

                    raise ValueError(
                        "Downloaded file is empty."
                    )

                if len(content) > 100 * 1024 * 1024:

                    raise ValueError(
                        "Dataset exceeds 100 MB limit."
                    )

                # ==================================
                # SAFE LOCAL FILENAME
                # ==================================

                safe_repo = re.sub(
                    r"[^a-zA-Z0-9_-]",
                    "_",
                    repo_name.replace("/", "_")
                )

                safe_file = re.sub(
                    r"[^a-zA-Z0-9_.-]",
                    "_",
                    Path(relative_path).name
                )

                filename = (
                    storage_dir
                    / f"github_{safe_repo}_{safe_file}"
                )

                counter = 1

                while filename.exists():

                    filename = (
                        storage_dir
                        / f"github_{safe_repo}_{counter}_{safe_file}"
                    )

                    counter += 1

                # ==================================
                # SAVE FILE
                # ==================================

                filename.write_bytes(content)

                # ==================================
                # VALIDATE DATASET
                # ==================================

                try:

                    df = self.read_dataset(filename)

                    if df is None or df.empty:

                        raise ValueError(
                            "Downloaded GitHub dataset is empty."
                        )

                    inspection = self.inspect_dataset(df)

                    if inspection["integrity_status"] != "valid":

                        raise ValueError(
                            "Downloaded GitHub dataset failed integrity validation."
                        )

                except Exception:

                    filename.unlink(missing_ok=True)

                    raise

                print(
                    f"GitHub dataset saved: {filename}"
                )

                return {

                    "status": "success",

                    "source": "GitHub",

                    "dataset_name": repo_name,

                    "repository_url": candidate.get("url"),

                    "filename": filename.name,

                    "file_path": str(filename),

                    "local_path": str(filename),

                    "rows": int(df.shape[0]),

                    "columns": int(df.shape[1]),

                    "column_names": [
                        str(column)
                        for column in df.columns
                    ],

                    "inspection": inspection

                }

            except Exception as error:

                errors.append(
                    f"{relative_path}: {str(error)}"
                )

                print(
                    f"GitHub file failed: {error}"
                )

        raise ValueError(
            "No valid GitHub dataset could be downloaded: "
            + "; ".join(errors)
        )
    # =====================================
    # REMOVE DUPLICATES
    # =====================================

    def remove_duplicates(self, results):

        unique = {}

        for item in results:

            key = (
                item["source"],
                item["name"].lower()
            )

            if key not in unique:

                unique[key] = item

            elif (
                item["relevance_score"]
                > unique[key]["relevance_score"]
            ):

                unique[key] = item

        return list(unique.values())

    # =====================================
    # DISCOVER DATASETS
    # =====================================

    def discover_datasets(self, prompt):

        if not prompt or not prompt.strip():

            return {
                "status": "error",
                "message": "Please provide a dataset requirement."
            }

        queries = self.generate_queries(prompt)

        print("\nDATASET SEARCH QUERIES:", queries)

        results = {

            "huggingface": self.search_huggingface(queries),
            "kaggle": self.search_kaggle(queries),
            "uci": self.search_uci(queries),
            "github": self.search_github(queries)

        }

        all_results = []

        for source_results in results.values():
            all_results.extend(source_results)

        all_results = self.remove_duplicates(all_results)

        all_results.sort(
            key=lambda item: item["relevance_score"],
            reverse=True
        )

        source_summary = {
            source: len(items)
            for source, items in results.items()
        }

        return {

            "status": "success",
            "original_prompt": prompt,
            "requested_domain": self.identify_domain(prompt),
            "search_queries": queries,
            "total_datasets_found": len(all_results),
            "source_summary": source_summary,
            "datasets": all_results[:100]

        }

    # =====================================
    # DATASET RANKING
    # =====================================

    def rank_datasets(self, datasets, prompt):

        requested_domain = self.identify_domain(prompt)

        ranked = []

        preferred_datasets = {

            "iris": [
                "scikit-learn/iris",
                "scikit-learn/iris-dataset",
                "uciml/iris"
            ],

            "titanic": ["titanic"],
            "mnist": ["mnist"],
            "cifar": ["cifar"]

        }

        for dataset in datasets:

            name = dataset.get("name", "")
            description = dataset.get("description", "")

            name_lower = name.lower()
            text = f"{name} {description}".lower()

            score = 0

            if requested_domain:

                if requested_domain == "iris":

                    if name_lower in preferred_datasets["iris"]:
                        score += 200

                    elif re.search(
                        r"(^|[/.-])iris($|[/.-])",
                        name_lower
                    ):
                        score += 100

                    elif re.search(
                        r"\biris\b",
                        description.lower()
                    ):
                        score += 40

                    else:
                        score -= 100

                else:

                    if requested_domain in name_lower:
                        score += 100

                    elif requested_domain in text:
                        score += 40

                    else:
                        score -= 100

            score += float(
                dataset.get("relevance_score", 0)
            )

            if len(description.strip()) > 100:
                score += 5

            score += {
                "Hugging Face": 10,
                "Kaggle": 10,
                "UCI": 15,
                "GitHub": 3
            }.get(dataset.get("source"), 0)

            ranked.append({

                **dataset,
                "ranking_score": round(score, 2),
                "requested_domain": requested_domain

            })

        ranked.sort(
            key=lambda item: item["ranking_score"],
            reverse=True
        )

        return ranked

    # =====================================
    # INSPECT HUGGING FACE FILES
    # =====================================

    def inspect_huggingface_files(self, dataset_name):

        try:

            files = self.hf_api.list_repo_files(
                repo_id=dataset_name,
                repo_type="dataset"
            )

            supported_extensions = (
                ".csv",
                ".parquet",
                ".json",
                ".jsonl"
            )

            return [

                filename for filename in files

                if filename.lower().endswith(
                    supported_extensions
                )

            ]

        except Exception as error:

            print(
                f"Could not inspect {dataset_name}: {error}"
            )

            return []


    # =====================================
    # DOWNLOAD HUGGING FACE DATASET
    # =====================================

    def download_huggingface_dataset(
        self,
        dataset_name,
        storage_dir=None
    ):

        from huggingface_hub import hf_hub_download

        # =====================================
        # USER-SPECIFIC STORAGE
        # =====================================

        storage_dir = (
            Path(storage_dir)
            if storage_dir is not None
            else self.storage
        )

        storage_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        supported_extensions = (
            ".csv",
            ".xlsx",
            ".xls",
            ".parquet",
            ".json",
            ".jsonl"
        )

        # =====================================
        # INSPECT HUGGING FACE FILES
        # =====================================

        files = self.inspect_huggingface_files(
            dataset_name
        )

        files = [
            filename
            for filename in files
            if Path(filename).suffix.lower()
            in supported_extensions
        ]

        if not files:

            raise ValueError(
                "No supported CSV, Excel, Parquet or JSON files found."
            )

        # =====================================
        # FILE PRIORITY
        # =====================================

        priority = {
            ".csv": 0,
            ".parquet": 1,
            ".xlsx": 2,
            ".xls": 3,
            ".json": 4,
            ".jsonl": 5
        }

        files.sort(
            key=lambda name: priority.get(
                Path(name).suffix.lower(),
                99
            )
        )

        errors = []

        # =====================================
        # DOWNLOAD AND VALIDATE
        # =====================================

        for filename in files:

            local_path = None

            try:

                local_path = hf_hub_download(

                    repo_id=dataset_name,

                    filename=filename,

                    repo_type="dataset",

                    local_dir=str(storage_dir)

                )

                local_path = Path(local_path).resolve()

                # Ensure downloaded file belongs to user storage.

                try:

                    local_path.relative_to(
                        storage_dir.resolve()
                    )

                except ValueError:

                    raise ValueError(
                        "Downloaded file is outside user storage."
                    )

                # =================================
                # READ DATASET
                # =================================

                df = self.read_dataset(local_path)

                if df is None or df.empty:

                    raise ValueError(
                        "Dataset is empty."
                    )

                # =================================
                # STRUCTURAL VALIDATION
                # =================================

                inspection = self.inspect_dataset(df)

                if inspection["integrity_status"] != "valid":

                    raise ValueError(
                        "Dataset failed structural integrity validation."
                    )

                # =================================
                # QUALITY WARNINGS
                # =================================

                quality_warnings = []

                if inspection["missing_values"] > 0:

                    quality_warnings.append(
                        f"{inspection['missing_values']} missing values detected."
                    )

                if inspection["duplicate_rows"] > 0:

                    quality_warnings.append(
                        f"{inspection['duplicate_rows']} duplicate rows detected."
                    )

                # =================================
                # SUCCESS RESPONSE
                # =================================

                return {

                    "status": "success",

                    "name": dataset_name,

                    "dataset_name": dataset_name,

                    "source": "Hugging Face",

                    "filename": filename,

                    "local_path": str(local_path),

                    "file_path": str(local_path),

                    "rows": inspection["rows"],

                    "columns": inspection["columns"],

                    "column_names": inspection["column_names"],

                    "inspection": inspection,

                    "quality_warnings": quality_warnings

                }

            except Exception as error:

                errors.append(
                    f"{filename}: {str(error)}"
                )

        raise ValueError(
            "Could not download a usable dataset file: "
            + "; ".join(errors)
        )


    # =====================================
    # VALIDATE DOMAIN DATASET
    # =====================================

    # =============================================
    # DOMAIN-SPECIFIC DATASET VALIDATION
    # =============================================

    def validate_domain_dataset(self, df, domain):

        if df is None or df.empty:
            return False

        if df.shape[0] < 2 or df.shape[1] < 2:
            return False

        # NORMALIZE COLUMN NAMES

        columns = [
            re.sub(
                r"[^a-z0-9]",
                "",
                str(column).lower()
            )
            for column in df.columns
        ]

        # CHECK DUPLICATE OR EMPTY COLUMNS

        if len(columns) != len(set(columns)):
            return False

        if any(not column for column in columns):
            return False

        # IRIS CLASSIFICATION

        if domain == "iris":

            has_sepal = any(
                "sepal" in column
                for column in columns
            )

            has_petal = any(
                "petal" in column
                for column in columns
            )

            has_target = any(
                word in column
                for column in columns
                for word in [
                    "species",
                    "class",
                    "variety"
                ]
            )

            return (
                has_sepal
                and has_petal
                and has_target
            )

        # OTHER DOMAINS

        # No domain-specific rules available yet.
        # General structural validation still applies.

        return True


    # =====================================
    # UCI DATASET DOWNLOAD
    # =====================================

    def download_uci_dataset(
        self,
        candidate,
        storage_dir=None
    ):

        from ucimlrepo import fetch_ucirepo

        # =====================================
        # USER-SPECIFIC STORAGE
        # =====================================

        storage_dir = (
            Path(storage_dir)
            if storage_dir is not None
            else self.storage
        )

        storage_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        # =====================================
        # DATASET ID
        # =====================================

        dataset_id = candidate.get("dataset_id")

        if not dataset_id:

            raise ValueError(
                "UCI dataset ID is missing."
            )

        print(
            f"Downloading UCI dataset ID: {dataset_id}"
        )

        # =====================================
        # FETCH DATASET
        # =====================================

        dataset = fetch_ucirepo(
            id=int(dataset_id)
        )

        features = dataset.data.features

        targets = dataset.data.targets

        if features is None or features.empty:

            raise ValueError(
                "UCI dataset contains no feature data."
            )

        df = features.copy()

        # =====================================
        # COMBINE TARGET COLUMNS
        # =====================================

        if targets is not None and not targets.empty:

            for column in targets.columns:

                if column not in df.columns:

                    df[column] = targets[column]

        if df.empty:

            raise ValueError(
                "Downloaded UCI dataset is empty."
            )

        # =====================================
        # SAFE FILENAME
        # =====================================

        safe_name = re.sub(
            r"[^a-zA-Z0-9_-]",
            "_",
            candidate.get(
                "name",
                "uci_dataset"
            )
        )

        filename = (
            storage_dir /
            f"uci_{safe_name}.csv"
        )

        counter = 1

        while filename.exists():

            filename = (
                storage_dir /
                f"uci_{safe_name}_{counter}.csv"
            )

            counter += 1

        # =====================================
        # SAVE DATASET
        # =====================================

        df.to_csv(
            filename,
            index=False
        )

        filename = filename.resolve()

        print(
            f"UCI dataset saved: {filename}"
        )

        # =====================================
        # SUCCESS RESPONSE
        # =====================================

        return {

            "status": "success",

            "source": "UCI",

            "name": candidate.get("name"),

            "dataset_id": dataset_id,

            "filename": filename.name,

            "file_path": str(filename),

            "local_path": str(filename),

            "rows": int(df.shape[0]),

            "columns": int(df.shape[1]),

            "column_names": [
                str(column)
                for column in df.columns
            ],

            "shape": list(df.shape)

        }

    # =============================================
    # KAGGLE DATASET DOWNLOAD
    # =============================================

    def download_kaggle_dataset(
        self,
        candidate,
        storage_dir=None
    ):

        from kaggle.api.kaggle_api_extended import KaggleApi
        import re

        # =====================================
        # USER-SPECIFIC STORAGE
        # =====================================

        storage_dir = (
            Path(storage_dir)
            if storage_dir is not None
            else self.storage
        )

        storage_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        # =====================================
        # DATASET NAME
        # =====================================

        dataset_name = (
            candidate.get("name")
            if isinstance(candidate, dict)
            else candidate
        )

        if not dataset_name:

            raise ValueError(
                "Kaggle dataset name is missing."
            )

        print(
            f"Downloading Kaggle dataset: {dataset_name}"
        )

        # =====================================
        # KAGGLE AUTHENTICATION
        # =====================================

        api = KaggleApi()

        api.authenticate()

        # =====================================
        # SAFE DIRECTORY NAME
        # =====================================

        safe_name = re.sub(
            r"[^a-zA-Z0-9_-]",
            "_",
            dataset_name
        )

        download_dir = (
            storage_dir /
            f"kaggle_{safe_name}"
        )

        download_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        # =====================================
        # DOWNLOAD DATASET
        # =====================================

        api.dataset_download_files(
            dataset_name,
            path=str(download_dir),
            unzip=True,
            quiet=True
        )

        # =====================================
        # SUPPORTED FILE FORMATS
        # =====================================

        priority = {
            ".csv": 0,
            ".parquet": 1,
            ".xlsx": 2,
            ".xls": 3,
            ".json": 4,
            ".jsonl": 5
        }

        files = [

            path
            for path in download_dir.rglob("*")

            if path.is_file()
            and path.suffix.lower() in priority

        ]

        files.sort(
            key=lambda path: priority[
                path.suffix.lower()
            ]
        )

        if not files:

            raise ValueError(
                "Kaggle dataset contains no supported data files."
            )

        errors = []

        # =====================================
        # READ AND VALIDATE DATASET
        # =====================================

        for file_path in files:

            try:

                file_path = file_path.resolve()

                # Ensure file remains inside user storage.

                try:

                    file_path.relative_to(
                        storage_dir.resolve()
                    )

                except ValueError:

                    raise ValueError(
                        "Dataset file is outside user storage."
                    )

                # =================================
                # LOAD DATASET
                # =================================

                df = self.read_dataset(file_path)

                if df is None or df.empty:

                    raise ValueError(
                        "Dataset file is empty."
                    )

                # =================================
                # STRUCTURAL VALIDATION
                # =================================

                inspection = self.inspect_dataset(df)

                if inspection["integrity_status"] != "valid":

                    raise ValueError(
                        "Dataset failed structural integrity validation."
                    )

                # =================================
                # QUALITY WARNINGS
                # =================================

                quality_warnings = []

                if inspection["missing_values"] > 0:

                    quality_warnings.append(
                        f"{inspection['missing_values']} missing values detected."
                    )

                if inspection["duplicate_rows"] > 0:

                    quality_warnings.append(
                        f"{inspection['duplicate_rows']} duplicate rows detected."
                    )

                # =================================
                # SUCCESS RESPONSE
                # =================================

                return {

                    "status": "success",

                    "name": dataset_name,

                    "dataset_name": dataset_name,

                    "source": "Kaggle",

                    "filename": file_path.name,

                    "local_path": str(file_path),

                    "file_path": str(file_path),

                    "rows": int(df.shape[0]),

                    "columns": int(df.shape[1]),

                    "column_names": [
                        str(column)
                        for column in df.columns
                    ],

                    "inspection": inspection,

                    "quality_warnings": quality_warnings

                }

            except Exception as error:

                errors.append(
                    f"{file_path.name}: {str(error)}"
                )

        raise ValueError(
            "No usable Kaggle dataset file found: "
            + "; ".join(errors)
        )


    # =============================================
    # AUTOMATIC MULTI-SOURCE DATASET SELECTION
    # USER-SPECIFIC STORAGE
    # =============================================

    def select_and_download(
        self,
        prompt,
        user_email=None
    ):

        # =============================================
        # STEP 1: VALIDATE USER
        # =============================================

        if not user_email or not isinstance(user_email, str):

            raise ValueError(
                "Authenticated user email is required."
            )

        user_storage = self.get_user_storage(
            user_email
        )

        user_storage = user_storage.resolve()

        print(
            f"\nDataset storage: {user_storage}"
        )

        # =============================================
        # STEP 2: DISCOVER DATASETS
        # =============================================

        discovery = self.discover_datasets(prompt)

        datasets = discovery.get("datasets", [])

        source_summary = discovery.get(
            "source_summary",
            {}
        )

        source_names = {
            "huggingface": "Hugging Face",
            "kaggle": "Kaggle",
            "uci": "UCI",
            "github": "GitHub"
        }

        sources_searched = [
            source_names[source]
            for source in source_summary
            if source in source_names
        ]

        if not datasets:

            return {

                "status": "failed",

                "message": "No datasets were discovered.",

                "sources_searched": sources_searched,

                "source_summary": source_summary,

                "discovered_candidates": 0,

                "download_errors": [],

                "lifecycle": {
                    "discovered": False,
                    "downloaded": False,
                    "validated": False
                }

            }

        # =============================================
        # STEP 3: RANK DATASETS
        # =============================================

        ranked = self.rank_datasets(
            datasets,
            prompt
        )

        requested_domain = self.identify_domain(
            prompt
        )

        if requested_domain:

            ranked = [
                item
                for item in ranked
                if item.get("ranking_score", 0) > 0
            ]

        print("\nTOP RANKED DATASETS:")

        for item in ranked[:10]:

            print(
                item["name"],
                "|",
                item["source"],
                "| Score:",
                item.get("ranking_score", 0)
            )

        # =============================================
        # STEP 4: TRACK DOWNLOAD ATTEMPTS
        # =============================================

        download_errors = []

        attempted_candidates = []

        # =============================================
        # STEP 5: AUTOMATIC DOWNLOAD
        # =============================================

        for candidate in ranked[:30]:

            source = candidate.get("source")

            name = candidate.get(
                "name",
                "Unknown"
            )

            attempted_candidates.append({

                "dataset": name,

                "source": source,

                "ranking_score": candidate.get(
                    "ranking_score",
                    0
                )

            })

            print(
                f"\nTrying: {name} | Source: {source}"
            )

            try:

                # =====================================
                # DOWNLOAD INTO AUTHENTICATED USER FOLDER
                # =====================================

                if source == "Hugging Face":

                    result = self.download_huggingface_dataset(
                        name,
                        storage_dir=user_storage
                    )

                elif source == "UCI":

                    result = self.download_uci_dataset(
                        candidate,
                        storage_dir=user_storage
                    )

                elif source == "Kaggle":

                    result = self.download_kaggle_dataset(
                        candidate,
                        storage_dir=user_storage
                    )

                elif source == "GitHub":

                    result = self.download_github_dataset(
                        candidate,
                        storage_dir=user_storage
                    )

                else:

                    raise ValueError(
                        f"Unsupported source: {source}"
                    )

                if (
                    not result
                    or result.get("status") != "success"
                ):

                    raise ValueError(
                        "Dataset download failed."
                    )

                # =====================================
                # STEP 6: VALIDATE FILE PATH
                # =====================================

                file_path = (
                    result.get("local_path")
                    or result.get("file_path")
                )

                if not file_path:

                    raise ValueError(
                        "Downloaded dataset file path is missing."
                    )

                file_path = Path(
                    file_path
                ).resolve()

                # Prevent access to another user's directory.

                try:

                    file_path.relative_to(
                        user_storage
                    )

                except ValueError:

                    raise ValueError(
                        "Downloaded dataset is outside authenticated user storage."
                    )

                if not file_path.is_file():

                    raise FileNotFoundError(
                        "Downloaded dataset file does not exist."
                    )

                # =====================================
                # STEP 7: READ DATASET
                # =====================================

                df = self.read_dataset(
                    file_path
                )

                if df is None or df.empty:

                    raise ValueError(
                        "Downloaded dataset is empty."
                    )

                # =====================================
                # STEP 8: DOMAIN VALIDATION
                # =====================================

                if not self.validate_domain_dataset(
                    df,
                    requested_domain
                ):

                    raise ValueError(
                        "Dataset does not match requested domain."
                    )

                # =====================================
                # STEP 9: DATASET INSPECTION
                # =====================================

                inspection = self.inspect_dataset(
                    df
                )

                if inspection["integrity_status"] != "valid":

                    raise ValueError(
                        "Dataset failed structural integrity validation."
                    )

                # =====================================
                # STEP 10: DUPLICATE DETECTION
                # USER-SPECIFIC ONLY
                # =====================================

                duplicate_info = self.find_duplicate_dataset(
                    file_path,
                    storage_dir=user_storage
                )

                print(
                    "DUPLICATE DETECTED:",
                    duplicate_info["is_duplicate"]
                )

                # =====================================
                # STEP 11: METADATA EXTRACTION
                # =====================================

                metadata = self.extract_metadata(
                    file_path,
                    source=source
                )

                metadata["sha256"] = (
                    duplicate_info["sha256"]
                )

                metadata["duplicate_info"] = (
                    duplicate_info
                )

                # =====================================
                # STEP 12: QUALITY WARNINGS
                # =====================================

                quality_warnings = []

                if inspection["missing_values"] > 0:

                    quality_warnings.append(
                        f"{inspection['missing_values']} missing values detected."
                    )

                if inspection["duplicate_rows"] > 0:

                    quality_warnings.append(
                        f"{inspection['duplicate_rows']} duplicate rows detected."
                    )

                if duplicate_info["is_duplicate"]:

                    quality_warnings.append(
                        "Identical dataset file already exists in your account storage."
                    )

                # =====================================
                # STEP 13: FINAL SUCCESS RESULT
                # =====================================

                result.update({

                    "status": "success",

                    "name": name,

                    "source": source,

                    "file_path": str(file_path),

                    "local_path": str(file_path),

                    "rows": int(df.shape[0]),

                    "columns": int(df.shape[1]),

                    "column_names": [
                        str(column)
                        for column in df.columns
                    ],

                    "inspection": inspection,

                    "metadata": metadata,

                    "sha256": duplicate_info["sha256"],

                    "duplicate_info": duplicate_info,

                    "quality_warnings": quality_warnings,

                    "ranking_score": candidate.get(
                        "ranking_score",
                        0
                    ),

                    "requested_domain": requested_domain,

                    "discovered_candidates": len(ranked),

                    "sources_searched": sources_searched,

                    "source_summary": source_summary,

                    "attempted_candidates": attempted_candidates,

                    "download_errors": download_errors,

                    "final_source": source,

                    "user_email": user_email,

                    "lifecycle": {

                        "discovered": True,

                        "downloaded": True,

                        "validated": True

                    }

                })

                print(
                    f"\nSUCCESS: {name} downloaded and validated."
                )

                return result

            except Exception as error:

                error_details = {

                    "dataset": name,

                    "source": source,

                    "error": str(error)

                }

                download_errors.append(
                    error_details
                )

                print(
                    f"Candidate failed: {name} | "
                    f"{source} | {error}"
                )

                continue

        # =============================================
        # STEP 14: ALL CANDIDATES FAILED
        # =============================================

        return {

            "status": "failed",

            "message": (
                "No suitable dataset could be downloaded "
                "and validated."
            ),

            "requested_domain": requested_domain,

            "discovered_candidates": len(ranked),

            "sources_searched": sources_searched,

            "source_summary": source_summary,

            "attempted_candidates": attempted_candidates,

            "download_errors": download_errors,

            "lifecycle": {

                "discovered": True,

                "downloaded": False,

                "validated": False

            }

        }

       # =============================================
    # DATASET METADATA EXTRACTION
    # =============================================

    def extract_metadata(self, file_path, source=None):

        from datetime import datetime

        file_path = Path(file_path)

        if not file_path.exists():

            raise FileNotFoundError(
                f"Dataset file not found: {file_path}"
            )

        # READ DATASET

        df = self.read_dataset(file_path)

        # INSPECT DATASET

        inspection = self.inspect_dataset(df)

        # FILE INFORMATION

        file_size = file_path.stat().st_size

        file_size_mb = round(
            file_size / (1024 * 1024),
            3
        )

        extension = file_path.suffix.lower()

        format_names = {

            ".csv": "CSV",

            ".xlsx": "Excel",

            ".xls": "Excel",

            ".parquet": "Parquet",

            ".json": "JSON",

            ".jsonl": "JSONL"

        }

        # FINAL METADATA

        return {

            "dataset_name": file_path.stem,

            "source": source or "Local",

            "filename": file_path.name,

            "file_path": str(file_path.resolve()),

            "file_format": format_names.get(
                extension,
                "Unknown"
            ),

            "file_extension": extension,

            "file_size_bytes": file_size,

            "file_size_mb": file_size_mb,

            "rows": inspection["rows"],

            "columns": inspection["columns"],

            "column_names": inspection["column_names"],

            "data_types": inspection["data_types"],

            "missing_values": inspection["missing_values"],

            "duplicate_rows": inspection["duplicate_rows"],

            "integrity_status": inspection["integrity_status"],

            "created_at": datetime.now().isoformat(),

            "inspection": inspection

        }
    # =====================================
    # READ DOWNLOADED DATASET
    # =====================================

    # =============================================
    # READ SUPPORTED DATASET FORMATS
    # =============================================

    def read_dataset(self, file_path):

        file_path = Path(file_path)

        if not file_path.exists():
            raise FileNotFoundError(
                f"Dataset file not found: {file_path}"
            )

        extension = file_path.suffix.lower()

        # CSV
        if extension == ".csv":

            df = pd.read_csv(file_path)

        # EXCEL
        elif extension in [".xlsx", ".xls"]:

            df = pd.read_excel(file_path)

        # PARQUET
        elif extension == ".parquet":

            df = pd.read_parquet(file_path)

        # JSON / JSONL
        elif extension in [".json", ".jsonl"]:

            try:

                df = pd.read_json(
                    file_path,
                    lines=(extension == ".jsonl")
                )

            except ValueError:

                df = pd.read_json(file_path)

        else:

            raise ValueError(
                f"Unsupported dataset format: {extension}"
            )

        if df is None or df.empty:
            raise ValueError(
                "Dataset is empty or contains no readable records."
            )

        return df

    # =====================================
    # INSPECT DOWNLOADED DATASET
    # =====================================

    # =============================================
    # ADVANCED DATASET INSPECTION
    # =============================================

    def inspect_dataset(self, df):

        if df is None:
            raise ValueError("Dataset is not loaded.")

        if df.empty:
            raise ValueError("Dataset is empty.")

        if df.shape[1] == 0:
            raise ValueError("Dataset has no columns.")

        # BASIC INFORMATION

        rows = int(df.shape[0])
        columns = int(df.shape[1])

        column_names = [
            str(column) for column in df.columns
        ]

        # DUPLICATE COLUMN DETECTION

        duplicate_columns = [
            str(column)
            for column in df.columns[
                df.columns.duplicated(keep=False)
            ]
        ]

        # EMPTY COLUMN DETECTION

        empty_columns = [
            str(column)
            for column in df.columns
            if df[column].isna().all()
        ]

        # BLANK COLUMN NAME DETECTION

        blank_columns = [
            str(column)
            for column in df.columns
            if not str(column).strip()
        ]

        # MISSING VALUES

        missing_values = int(
            df.isna().sum().sum()
        )

        missing_percentage = round(
            (missing_values / (rows * columns)) * 100,
            2
        )

        missing_by_column = {
            str(column): int(count)
            for column, count in df.isna().sum().items()
        }

        # DUPLICATE ROWS

        duplicate_rows = int(
            df.duplicated().sum()
        )

        duplicate_percentage = round(
            (duplicate_rows / rows) * 100,
            2
        )

        # EMPTY ROWS

        empty_rows = int(
            df.isna().all(axis=1).sum()
        )

        # DATA TYPES

        data_types = {
            str(column): str(dtype)
            for column, dtype in df.dtypes.items()
        }

        # INTEGRITY SUMMARY

        integrity = {

            "is_empty": False,

            "has_duplicate_columns": bool(
                duplicate_columns
            ),

            "has_empty_columns": bool(
                empty_columns
            ),

            "has_blank_column_names": bool(
                blank_columns
            ),

            "has_missing_values": missing_values > 0,

            "has_duplicate_rows": duplicate_rows > 0,

            "has_empty_rows": empty_rows > 0

        }

        # OVERALL STRUCTURAL STATUS

        structural_errors = (
            bool(duplicate_columns)
            or bool(blank_columns)
            or bool(empty_columns)
        )

        integrity_status = (
            "invalid"
            if structural_errors
            else "valid"
        )

        # FINAL RESULT

        return {

            "rows": rows,

            "columns": columns,

            "column_names": column_names,

            "data_types": data_types,

            "missing_values": missing_values,

            "missing_percentage": missing_percentage,

            "missing_by_column": missing_by_column,

            "duplicate_rows": duplicate_rows,

            "duplicate_percentage": duplicate_percentage,

            "empty_rows": empty_rows,

            "duplicate_columns": duplicate_columns,

            "empty_columns": empty_columns,

            "blank_columns": blank_columns,

            "integrity_status": integrity_status,

            "integrity": integrity,

            "preview": df.head(10).to_dict(
                orient="records"
            )

        }



# =====================================
# DATASET COLLECTION INSTANCE
# =====================================

dataset_collection = DatasetCollection()
