import json
import random

import pandas as pd
import numpy as np

from collections import defaultdict
from copy import deepcopy

from . import matchings
import torch
from . import Fuzzy2Arithmetics as f2A
from . import helperBenchmark as hb

from numba import njit


class Dataset:
    """Dataset class for the course recommendation system.

    This class handles data loading, processing, and analysis for the recommendation system.
    It manages three main types of data with mastery levels:
    - Learner profiles and their skill mastery levels (1-3)
    - Job requirements and their required skill levels (1-3)
    - Course information including:
        * Required skill levels (prerequisites)
        * Provided skill levels (learning outcomes)

    The class implements the Mastery-Levels approach, where skills are represented
    with different levels of proficiency (1-3) instead of binary values.
    """

    # VERIFIED (dependencies: load_data, get_jobs_inverted_index)
    def __init__(self, config):
        """Initialize the Dataset with configuration parameters.

        Args:
            config (dict): Configuration dictionary containing:
                - Data paths (taxonomy, courses, resumes, jobs)
                - Processing parameters (level_3, max_cv_skills)
                - Dataset size parameters (nb_courses, nb_cvs, nb_jobs)
                - Random seed for reproducibility
        """
        self.config = config
        if self.config.get("set_dataset_seed", False):
            self.seed = self.config.get("dataset_seed", 42)
        self.fuzzyMode = self.config.get("fuzzyMode", 0)
        self.trainProportion = self.config.get("trainProportion", None)
        self.syntheticTrainingProportion = self.config.get("syntheticTrainingProportion", None)
        
        self.use_external_preferences = self.config.get("preferences_path", None) is not None
        self.use_external_training = self.config.get("training_path", None) is not None
        
        self.load_data()
        self.get_jobs_inverted_index()

    # VERIFIED
    # ATTRIBUTE DEPENDENCIES: learners, jobs, courses, skills
    def __str__(self):
        """Return a concise human-readable summary of dataset sizes."""
        return (
            f"Dataset with {len(self.learners)} learners, "
            f"{len(self.jobs)} jobs, "
            f"{len(self.courses)} courses and "
            f"{len(self.skills)} skills."
        )

    # VERIFIED (dependencies: load_skills, load_mastery_levels, load_learners, load_jobs, load_courses, get_subsample, make_course_consistent [fuzzy 0])
    # NON CRITICAL TO CHECK: extend make_course_consistent with fuzzy I and fuzzy II
    # ATTRIBUTE DEPENDENCIES: seed, fuzzyMode
    def load_data(self):
        """Load the data from the files specified in the config and store it in the class attributes"""
        self.rng = random.Random(self.seed)
        self.load_skills()
        self.load_mastery_levels()
        self.load_learners()
        if self.use_external_preferences:
            self.load_external_preferences()
        self.load_jobs()
        self.load_courses()
        self.get_subsample()
        self.make_course_consistent()
    
    # VERIFIED (dependencies: None)
    # ATTRIBUTES DEPENDENCIES: config [taxonomy_path, level_3], skills
    def load_skills(self):
        """
        Loads skills from a taxonomy file into the instance, processes them based on configuration,
        and creates a mapping of skills to integer indices.

        The method reads a CSV file specified in the configuration and processes the skills
        either by extracting unique values from the 'Type Level 3' column (if level_3 is True)
        or using the 'unique_id' column (if level_3 is False). It populates `self.skills` with
        a set of skills and `self.skills2int` with a dictionary mapping skills to integer indices.

        Attributes Modified:
            self.skills (set): A set of unique skill identifiers or level 3 types.
            self.skills2int (dict): A dictionary mapping skill identifiers to integer indices.

        Raises:
            FileNotFoundError: If the taxonomy file path in `self.config["taxonomy_path"]` is invalid.
            KeyError: If required columns ('unique_id' or 'Type Level 3') are missing in the CSV file.
        """
        # load the skills from the taxonomy file
        self.skills = pd.read_csv(self.config["taxonomy_path"])

        # If level_3 is true, we only use the level 3 of the skill taxonomy
        # Note: A single taxonomy skill may be shared across multiple skills. Using Level 3 taxonomy is preferred
        # as it maintains effective skill categorization. Levels 1 or 2 are too broad, resulting in overly general domains.
        if self.config["level_3"]:
            # Get all the unique values in column Type Level 3
            level2int = {
                level: i for i, level in enumerate(self.skills["Type Level 3"].unique())
            }

            # Make a dict from column unique_id to column Type Level 3
            skills_dict = dict(
                zip(self.skills["unique_id"], self.skills["Type Level 3"])
            )

            # Map skills_dict values to level2int
            self.skills2int = {
                key: level2int[value] for key, value in skills_dict.items()
            }
            self.skills = set(self.skills2int.values())
        # If level_3 is false, we use the unique_id column as the skills
        else:
            self.skills = set(self.skills["unique_id"])
            self.skills2int = {skill: i for i, skill in enumerate(self.skills)}

    # VERIFIED (dependencies: None)
    # ATTRIBUTES DEPENDENCIES: config [mastery_levels_path]
    def load_mastery_levels(self):
        """Load the mastery levels from the file specified in the config and store it in the class attribute"""
        self.mastery_levels = json.load(open(self.config["mastery_levels_path"]))

    # VERIFIED (dependencies: None)
    # NON CRITICAL TO CHECK: in acquire mode, is passing to absolute triangle a correct action to compute average of triangles ?
    # ATTRIBUTES DEPENDENCIES: skills2int, fuzzyMode, mastery_levels
    def get_avg_skills(self, skill_list, replace_unk, mode:str):
        """Compute averaged (rounded) mastery per skill, mapping unknown (-1) to replace_unk.
        mode can be acquire or require. If acquire, work with triangle, otherwise, work with ramps [require] (Apply only if fuzzy mode II).
        """
        avg_skills = defaultdict(list)
        for skill, mastery_level in skill_list:
            # If the mastery level is a string and is in the mastery levels, we replace it with the corresponding value
            # Alternatively, we do the same if fuzzy
            
            # Fuzzy I and Fuzzy II
            if self.fuzzyMode > 0:
                skill = self.skills2int[skill]
                avg_skills[skill].append(mastery_level)
            elif self.fuzzyMode == 0 and isinstance(mastery_level, str) and mastery_level in self.mastery_levels:
                mastery_level = self.mastery_levels[mastery_level]
                if mastery_level == -1:
                    mastery_level = replace_unk
                skill = self.skills2int[skill]
                avg_skills[skill].append(mastery_level)
                
        # We take the average of the mastery levels for each skill because on our dataset we can have multiple mastery levels for the same skill (basically tier 4 to tier 3 mapping)
        for skill in avg_skills.keys():
            
            # If we are working with Fuzzy II, then use fuzzy arithmetics
            if self.fuzzyMode == 2 and mode=="acquire":
                # Bounded Fuzzy II Average:  we guarantee everything stays between 0 and 1
                m = len(avg_skills[skill])
                e = sum(i[0] for i in avg_skills[skill])
                el = sum(i[0]-i[1] for i in avg_skills[skill])
                er = sum(i[0]+i[2] for i in avg_skills[skill])
                
                # Compute the division
                nu = {el/m, er/m}
                
                # No need to add bound during retransfer into TFN because 0 <= min(nu) <= e/m <= max(nu) <=1
                avg_skills[skill] = [round(e/m,6), round(e/m-min(nu),6), round(max(nu)-e/m,6)]
                continue
            elif self.fuzzyMode == 2 and mode=="require":
                # Reminder el >= e, this is average ramp (already absolute)
                m = len(avg_skills[skill])
                e = sum(i[0] for i in avg_skills[skill])
                el = sum(i[1] for i in avg_skills[skill])
                avg_skills[skill] = [round(e/m,6), round(el/m,6)]
                continue
            
            # Else continue with normal arithmetics
            avg_skills[skill] = sum(avg_skills[skill]) / len(avg_skills[skill])
            if self.fuzzyMode == 0:
                avg_skills[skill] = round(avg_skills[skill])
            elif self.fuzzyMode == 1 :
                avg_skills[skill] = round(avg_skills[skill], 6)

        return avg_skills

    # SEEM NOT TO BE USED ANYWHERE
    def get_base_skills(self, skill_list):
        """
        Convert a learner's list of type-4 skills to a unique set of type-3 base skills.

        Args:
            skill_list (list of tuples): Each tuple contains (skill_id, mastery_level),
                                        e.g., (1024, 'beginner').

        Returns:
            set: A set of base skill IDs (type-3) derived from the input skill list.
                The number of base skills may be less than or equal to the original list,
                due to mapping multiple type-4 skills to the same base skill.
        """
        base_skills = set()
        for skill, mastery_level in skill_list:
            # If the mastery level is a string and is in the mastery levels, we replace it with the corresponding value
            if isinstance(mastery_level, str) and mastery_level in self.mastery_levels:
                # Mapping skills type 4 of learners to type 3
                try:
                    base_skills.add(self.skills2int[skill])
                except KeyError:
                    continue

        return base_skills

    # VERIFIED (dependencies: get_avg_skills [acquire])
    # ATTRIBUTES DEPENDENCIES: config [cv_path, max_cv_skills], skills, fuzzyMode
    def load_learners(self, replace_unk=1, learner_path:str = None):
        """Load and process learner profiles from the CV data."""
        if learner_path is None:
            learners = json.load(open(self.config["cv_path"]))
        else:
            learners = json.load(open(learner_path))
        self.max_learner_skills = self.config["max_cv_skills"]
        self.learners_index = dict()

        if self.fuzzyMode == 0:
            self.learners = np.zeros((len(learners), len(self.skills)), dtype=int)
        elif self.fuzzyMode == 1:
            self.learners = np.zeros((len(learners), len(self.skills)), dtype=float)
        elif self.fuzzyMode == 2:
            self.learners = np.zeros((len(learners), len(self.skills), 3), dtype=float)
        index = 0

        for learner_id, learner in learners.items():
            # Get average skill levels for each skill
            learner_skills = self.get_avg_skills(learner, replace_unk, mode="acquire")

            # Skip learners with too many skills
            if len(learner_skills) > self.max_learner_skills:
                continue

            # Fill skill matrix with mastery levels
            for skill, level in learner_skills.items():
                self.learners[index][skill] = level

            # Create bidirectional mapping between learner ID and matrix index
            self.learners_index[index] = learner_id
            self.learners_index[learner_id] = index

            index += 1

        # Trim matrix to actual number of learners
        self.learners = self.learners[:index]

    def load_external_preferences(self) -> None:
        # Retrieve full preferences
        preferences = json.load(open(self.config["preferences_path"]))
        
        # Prepare the set of learners want
        self.learners_wants = np.zeros_like(self.learners)
        self.learners_avoids = np.zeros_like(self.learners)
        
        # For each learner retrieve their preferences (negative: don't want, positive:want, neutral: don't care)
        for learner, pref in preferences.items():
            
            # Get the preferences iff the learner is in the dataset
            ind = self.learners_index.get(learner, None)
            if ind is None:
                continue
            pref_arr = np.array(pref)
            
            # If fuzzy I or crisp, proceed normally
            if self.fuzzyMode < 2:
                self.learners_wants[ind, :] = pref_arr[:,1] > 0
                self.learners_avoids[ind, :] = pref_arr[:,1] < 0
            
            # Otherwise, repeat dimension to match the shape
            elif self.fuzzyMode == 2:
                self.learners_wants[ind, :] = np.repeat([pref_arr[:,1] > 0], 3, axis=0).T
                self.learners_avoids[ind, :] = np.repeat([pref_arr[:,1] < 0], 3, axis=0).T
                
    # VERIFIED (dependencies: get_avg_skills [require])
    # ATTRIBUTES DEPENDENCIES: config [job_path], fuzzyMode, skills
    def load_jobs(self, replace_unk=3):
        """Load the jobs from the file specified in the config and store it in the class attribute.
        Only jobs with at least one required skill are kept.

        Args:
            replace_unk (int, optional): The value to replace the unknown mastery levels. Defaults to 3.
        """
        jobs = json.load(open(self.config["job_path"]))
        
        # Select the right version depending on fuzzification mode
        if self.fuzzyMode == 0:
            self.jobs = np.zeros((len(jobs), len(self.skills)), dtype=int)
        elif self.fuzzyMode == 1:
            self.jobs = np.zeros((len(jobs), len(self.skills)), dtype=float)
        elif self.fuzzyMode == 2:
            self.jobs = np.zeros((len(jobs), len(self.skills), 2), dtype=float)
        
        self.jobs_index = dict()
        index = 0
        for job_id, job in jobs.items():
            self.jobs_index[index] = job_id
            self.jobs_index[job_id] = index

            # Get average skill levels for each skill
            job_skills = self.get_avg_skills(job, replace_unk, mode="require")

            for skill, level in job_skills.items():
                self.jobs[index][skill] = level
            index += 1
        # print(f"THESE ARE JOBS: {self.jobs}")
        # print(f"THESE ARE jobs_index: {self.jobs_index}")

    # VERIFIED (dependencies: get_avg_skills [acquire, require])
    # ATTRIBUTES DEPENDENCIES: config [course_path], fuzzyMode, skills
    def load_courses(self, replace_unk=2):
        """Load the courses from the file specified in the config and store it in the class attribute.
        Only courses with at least one provided skill are kept.

        Args:
            replace_unk (int, optional): The value to replace the unknown mastery levels. Defaults to 2.
        """
        courses = json.load(open(self.config["course_path"]))
        
        if self.fuzzyMode == 0:
            self.courses = np.zeros((len(courses), 2, len(self.skills)), dtype=int)
        elif self.fuzzyMode == 1:
            self.courses = np.zeros((len(courses), 2, len(self.skills)), dtype=float)
        elif self.fuzzyMode == 2:
            self.courses = np.zeros((len(courses), 2, len(self.skills), 3), dtype=float)

        self.courses_index = dict()
        index = 0
        for course_id, course in courses.items():
            # Skip courses with no provided skills
            if "to_acquire" not in course:
                continue

            self.courses_index[course_id] = index
            self.courses_index[index] = course_id

            # Get average skill levels for provided skills
            provided_skills = self.get_avg_skills(course["to_acquire"], replace_unk, "acquire")
            for skill, level in provided_skills.items():
                self.courses[index,1,skill] = level

            # Process required skills if they exist
            if "required" in course:
                required_skills = self.get_avg_skills(course["required"], replace_unk, "require")
                for skill, level in required_skills.items():
                    if self.fuzzyMode == 2:
                        self.courses[index,0,skill,:2] = level
                        continue
                    self.courses[index,0,skill] = level
            index += 1
            # update the courses numpy array with the correct number of rows
        self.courses = self.courses[:index]

    # VERIFIED (dependencies: None)
    # ATTRIBUTES DEPENDENCIES: config [nb_cvs, nb_jobs, nb_courses], learners, learners_index, jobs, jobs_index, courses, courses_index, seed
    def get_subsample(self):
        """Get a subsample of the dataset based on the config parameters"""
        random.seed(self.seed)
        if self.config["nb_cvs"] != -1:
            # get a random sample of self.config["nb_cvs"] of ids from 0 to len(self.learners)
            learners_ids = random.sample(
                range(len(self.learners)), self.config["nb_cvs"]
            )
            # update the learners numpy array and the learners_index dictionary with the sampled ids
            self.learners = self.learners[learners_ids]
            self.learners_index = {
                i: self.learners_index[index] for i, index in enumerate(learners_ids)
            }
            self.learners_index.update({v: k for k, v in self.learners_index.items()})
        if self.config["nb_jobs"] != -1:
            jobs_ids = random.sample(range(len(self.jobs)), self.config["nb_jobs"])
            self.jobs = self.jobs[jobs_ids]
            self.jobs_index = {
                i: self.jobs_index[index] for i, index in enumerate(jobs_ids)
            }
            self.jobs_index.update({v: k for k, v in self.jobs_index.items()})
        if self.config["nb_courses"] != -1:
            courses_ids = random.sample(
                range(len(self.courses)), self.config["nb_courses"]
            )
            self.courses = self.courses[courses_ids]
            self.courses_index = {
                i: self.courses_index[index] for i, index in enumerate(courses_ids)
            }
            self.courses_index.update({v: k for k, v in self.courses_index.items()})

    # NOT USED IN FUZZY I NOR FUZZY II
    def make_course_consistent(self):
        """Make the courses consistent by removing the skills that are provided and required at the same time.
        In binary case (only care about having/not having skills), if a course both requires and provides a skill,
        we remove the requirement since the learner can learn that skill from the course.
        Also remove requirements for skills that are not provided by the course (inconsistent case)."""
        for course in self.courses:
            for skill_id in range(len(self.skills)):
                required_level = course[0][skill_id]
                provided_level = course[1][skill_id]
                
                # Case where provided are below the requirements
                if self.fuzzyMode < 2:
                    if provided_level != 0 and provided_level <= required_level:
                        if self.fuzzyMode == 0:
                            course[0][skill_id] = provided_level - 1
                        elif self.fuzzyMode == 1:
                            course[0][skill_id] = min(provided_level, required_level) # Should be min(provided_level, required_level in fuzzy) 
                
                # Fuzzy II
                elif self.fuzzyMode == 2:
                    ep, clp, crp = provided_level.T
                    er, cr, _ = required_level.T
                    if (ep - clp < cr or ep < er) and (ep+crp!=0):
                        course[0][skill_id][0] = min(ep, er)
                        course[0][skill_id][1] = min(cr, ep-clp)
                        
    # VERIFIED (dependencies: None)
    # ATTRIBUTES DEPENDENCIES: fuzzyMode, jobs
    def get_jobs_inverted_index(self):
        """Get the inverted index for the jobs. The inverted index is a dictionary that maps the skill to the jobs that require it"""
        self.jobs_inverted_index = defaultdict(set)
        for i, job in enumerate(self.jobs):
            for skill, level in enumerate(job):
                # Special case with Fuzzy 2, level[0] correspond to er, since cr <= er, then if er = 0 => cr = 0 and that job has no requirements for the given skill
                if self.fuzzyMode == 2 and level[0] > 0:
                    self.jobs_inverted_index[skill].add(i)
                elif self.fuzzyMode < 2 and level > 0:
                    self.jobs_inverted_index[skill].add(i)

    # (dependencies: _nb_applicable_jobs_numba [Fuzzy I], _nb_fuzzyII_applicable_jobs_numba, minimumInclusionDegree)
    # CRITICAL TO CHECK: Compare Minimum Inclusion degree with what is done with crisp. Somehow, it looks like fractional matching is also used here.
    # CRITICAL TO CHECK: Result in Fuzzy II are float, but using threshold, it could be converted to integer again
    # ATTRIBUTES DEPENDENCIES: jobs, fuzzyMode
    def get_nb_applicable_jobs(self, learner, threshold, jobs = None):
        """Get the number of applicable jobs for a learner

        Args:
            learner (ndarray): list of skills and mastery level of the learner
            threshold (float): the threshold for the matching
            jobs (ndarray): list of jobs the learner want to apply to (optional) if None, use self.jobs

        Returns:
            int: the number of applicable jobs
        """
        if jobs is None:
            jobs = self.jobs
        if self.config.get("use_numba", True):
            if self.fuzzyMode < 2:
                nb_applicable_jobs = int(_nb_applicable_jobs_numba(learner, jobs, threshold))
            elif self.fuzzyMode == 2:
                nb_applicable_jobs = int(_nb_FuzzyII_applicable_jobs_numba(learner, jobs, threshold))
            return nb_applicable_jobs

        # Early exit: no jobs or no required skills anywhere
        if self.fuzzyMode < 2:
            job_required_counts = np.count_nonzero(self.jobs, axis=1)  # denominator per job
        elif self.fuzzyMode == 2:
            job_required_counts = np.count_nonzero(self.jobs[:,:,0], axis=1)
        
        if job_required_counts.size == 0 or not np.any(job_required_counts):
            return 0
        
        
        # Element-wise fractions for ALL skills (not only learner's nonzeros):
        # - where job requires a skill (job_s > 0): min(learner_s, job_s) / job_s
        # - where job_s == 0: leave 0 (no contribution)
        job_req = self.jobs  # shape: [J, S]
        if self.fuzzyMode < 2:
            required_mask = job_req > 0  # shape: [J, S]
            per_skill_fraction = np.divide(
                np.minimum(learner, job_req),  # broadcasts learner [S] over [J,S]
                job_req,
                out=np.zeros_like(job_req, dtype=float),
                where=required_mask
            )  # values in [0, 1], shape: [J, S]
        elif self.fuzzyMode == 2:
            required_mask = job_req[:,:,0] > 0  # shape: [J, S]
            per_skill_fraction = f2A.fuzzyRequirementFractionalMatch(np.expand_dims(learner, axis=0), job_req)
            per_skill_fraction[~required_mask] = 0  # values in [0, 1], shape: [J, S]
            
        # Average across required skills for each job
        per_job_sum = per_skill_fraction.sum(axis=1)  # shape: [J]
        per_job_match = np.divide(
            per_job_sum,
            job_required_counts,
            out=np.zeros_like(per_job_sum, dtype=float),
            where=(job_required_counts > 0)
        )  # shape: [J], each in [0, 1]

        # Count jobs meeting the threshold
        nb_applicable_jobs = int(np.sum(per_job_match >= threshold))
        return nb_applicable_jobs

    # SEEM NOT TO BE USED ANYWHERE
    def get_avg_applicable_jobs(self, threshold, jobs = None):
        """Get the average number of applicable jobs for all the learners

        Args:
            threshold (float): the threshold for the matching

        Returns:
            float: the average number of applicable jobs
        """
        if jobs is None:
            jobs = self.jobs
        avg_applicable_jobs = 0
        for learner in self.learners:
            avg_applicable_jobs += self.get_nb_applicable_jobs(learner, threshold, jobs=jobs)
        avg_applicable_jobs /= len(self.learners)
        return avg_applicable_jobs

    # SEEM NOT TO BE USED ANYWHERE APART FROM AVG WHICH IS ALSO NOT USED ANYWHERE
    def get_learner_attractiveness(self, learner):
        """Calculate a learner's attractiveness in the job market.

        This function measures how many jobs require at least one of the
        learner's current skills. It provides a basic measure of the learner's
        marketability based on their current skill set.

        Args:
            learner (np.ndarray): Learner's skill vector where 1 indicates
                                possession of a skill and 0 indicates absence.

        Returns:
            int: Number of jobs that require at least one of the learner's skills.
        """
        attractiveness = 0
        skills = np.nonzero(learner)[0]

        for skill in skills:
            if skill in self.jobs_inverted_index:
                attractiveness += len(self.jobs_inverted_index[skill])
        return attractiveness

    # SEEM NOT TO BE USED ANYWHERE
    def get_avg_learner_attractiveness(self):
        """Calculate the average attractiveness across all learners.

        This function provides a measure of the overall marketability of
        the learner population based on their current skill sets.

        Returns:
            float: The average number of jobs that require at least one
                  of each learner's skills.
        """
        attractiveness = 0
        for learner in self.learners:
            attractiveness += self.get_learner_attractiveness(learner)
        attractiveness /= len(self.learners)
        return attractiveness

    # NOT USED IN UIR
    def get_learner_missing_skills(self, learner: np.ndarray, job_id: int, jobs: np.ndarray = None) -> np.ndarray:
        """
        Return a boolean mask of missing skills for a given job.

        A skill is considered missing if the learner's mastery level is strictly
        below the job requirement for that skill.

        Args:
            learner (np.ndarray): Learner skill vector (mastery levels).
            job_id (int): Index of the job/goal.

        Returns:
            np.ndarray: Boolean mask of shape (nb_skills,), where True indicates
                        that the corresponding skill is missing for the job.
        """
        if jobs is None:
            jobs = self.jobs
        job_skills = jobs[job_id]
        # Missing skill <=> required level > learner level
        return job_skills > learner

    def get_trainTestSplit(self, trainProportion:float = None, syntheticTrainingProportion:float = None) -> tuple["Dataset", "Dataset"]:
        """Function to generate a train test split of training proportion `trainProportion`. If `None`, the training set is not used as training but as evaluation only, random samples are used in training instead. 
        If the training proportion is between 0 and 1, then the `syntheticTrainingProportion` is used. This proportion define how frequent are random samples used during training. If set to `None`, then only synthetic data
        are used for training as well. 

        Returns:
            tuple[Dataset, Dataset]: The training and test set.
        """
        
        # Generate the training set and the test set
        train_data = deepcopy(self)
        test_data = deepcopy(self)
        
        
        # If trainProportion is None, then, we consider the training to use synthetic data only and the evaluation to use real cvs only
        if trainProportion is None or syntheticTrainingProportion is None:
            return (train_data, test_data)

        # If we use a proportion, then compute the number of cvs in the training set
        nTraining = (self.learners.shape[0]*trainProportion).__floor__()
        
        # If the training set is empty, use synthetic data only
        if nTraining == 0:
            return (train_data, test_data)

        # Otherwise, use training data
        initial_index = {k for k in self.learners_index.keys() if isinstance(k, int)} # Check with int because it is a bidirectional dict
        train_index = set(map(int, self.rng.sample(list(initial_index), nTraining))) # Random.sample has replace=False builtin
        test_index = initial_index.difference(train_index)
        
        # Compute the new learners index and reindex
        learners_train_index = {k:v for k,v in self.learners_index.items() if k in train_index}
        learners_test_index = {k:v for k,v in self.learners_index.items() if k in test_index}
        
        # Compute training and test learners
        learners_train = self.learners[list(train_index),:]
        learners_test = self.learners[list(test_index),:]
        
        # Reindex
        learners_train_index = {k:v for k,v in enumerate(learners_train_index.values())}
        learners_train_index |= {v:k for k,v in learners_train_index.items()}
        learners_test_index = {k:v for k,v in enumerate(learners_test_index.values())}
        learners_test_index |= {v:k for k,v in learners_test_index.items()}

        # Fill the training set
        train_data.learners = learners_train
        train_data.learners_index = learners_train_index
        train_data.trainProportion = trainProportion
        train_data.syntheticTrainingProportion = syntheticTrainingProportion
        
        # Fill the test set
        test_data.learners = learners_test
        test_data.learners_index = learners_test_index
        
        # Return the instance
        return (train_data, test_data)

    def get_externalTrainTestSplit(self) -> tuple["Dataset", "Dataset"]:
        # Generate the training set and the test set
        train_data = deepcopy(self)
        test_data = deepcopy(self)
        
        # Load learners
        train_data.load_learners(learner_path=self.config["training_path"])
        test_data.load_learners(learner_path=self.config["eval_path"])
        
        # Learners with external preferences
        if self.use_external_preferences:
            train_data.load_external_preferences()
            test_data.load_external_preferences()
        
        # Return the training set and the test set
        return train_data, test_data
        
# NOT USED IN FUZZY II
@njit(cache=True)
def _nb_applicable_jobs_numba(learner: np.ndarray, jobs: np.ndarray, threshold: float) -> int:
    """Compute the number of applicable jobs using Numba (speed-optimized).

    A job counts as applicable if the average per-required-skill match
    min(learner_s, job_s)/job_s across its required skills is ≥ threshold.
    """
    J, S = jobs.shape
    count = 0
    for j in range(J):  # loop over jobs
        denom = 0
        acc = 0.0
        for s in range(S):  # loop over skills
            req = jobs[j, s]
            if req > 0:  # required skill
                denom += 1
                lv = learner[s]
                acc += (lv if lv < req else req) / req
        if denom > 0:
            score = acc / denom  # average matching
            if score >= threshold:
                count += 1
    return count


@njit(cache=True)
def _nb_FuzzyII_applicable_jobs_numba(learner: np.ndarray, jobs: np.ndarray, threshold: float) -> int:

    J, S, _ = jobs.shape
    count = 0
    for j in range(J):  # loop over jobs
        denom = 0
        acc = 0.0
        for s in range(S):  # loop over skills
            er = jobs[j, s, 0]
            cr = jobs[j, s, 1]
            if er > 0:  # required skill
                denom += 1
                ep = learner[s, 0]
                elp = ep - learner[s, 1]
                erp = ep + learner[s, 2]
                
                ed = ep/er if ep < er and er != 0 else 1
                edl = elp/cr if elp < cr and cr != 0 else 1
                edr = erp/er if erp < er and er != 0 else 1
                acc += (ed+edl+edr)/3
        if denom > 0:
            score = acc / denom  # average matching
            if score >= threshold:
                count += 1
    return count
