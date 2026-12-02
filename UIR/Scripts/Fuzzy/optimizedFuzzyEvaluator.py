# This evaluator check in a one out vs all manner
# Import data structure manager
import pandas as pd
import numpy as np

# Import helpers
import taxonomy_explorer as te
from typing import Any
from copy import deepcopy

# Import fuzzification tools
from fuzzifier import (
    SimpleFuzzifier, 
    NeighbourResumeFuzzifier, 
    loadResumes, loadMasteryLevels,
    generateTrainTestResumes_and_save
)

def computeSingleSquaredError(y:float, ypred:float) -> float:
    """Compute a single component of Root Mean Squared Error (RMSE), here the squared error for a single observation.

    Args:
        y (float): The real value
        ypred (float): The predicted value

    Returns:
        float: The squared error $(y-\\hat{y})**2)$.
    """
    return (y-ypred)**2

def computeSingleNeighbourAccuracy(y:float, ypred:float, knownPossibleMasteryLevel:np.ndarray[float]) -> bool:
    """Function to compute a single component of Nearest Neighbour Accuracy (NNACC), namely if the predicted value is the nearest neighbour of y with respect to all possible value it could have took.

    Args:
        y (float): The real value
        ypred (float): The predicted value
        knownPossibleMasteryLevel (np.ndarray[float]): The different possible levels for Y

    Returns:
        bool: True if prediction is equal to real value, or that $\\forall y^*\\in knownPossibleMasteryLevels : |y-\\hat{y}|\\le |\\hat{y}-y^*|$. False otherwise
    """
    # If predication and real values are equal, then return true.
    if y == ypred:
        return True
    
    # Compute the distance to all known possible mastery level
    d = np.abs(ypred-knownPossibleMasteryLevel)
    
    # Take the closest
    closest = np.where(d == d.min())
    
    # If any of the closest is the real value, then return true, otherwise, return false
    if np.any(y == knownPossibleMasteryLevel[closest]):
        return True
    
    return False

def removeUnknowns(resumes:dict[str,list[list[int,str]]], masteryLevels:dict[str,Any]) -> dict[str,list[list[int,str]]]:
    """Function to remove all the skills, in a skill expertise set, having unknown expertise.

    Args:
        resumes (dict[str,list[list[int,str]]]): The resumes skill-expertise sets
        masteryLevels (dict[str,Any]): The mastery levels dict, corresponding to known expertise levels (beginner, intermediate, expert for example)

    Returns:
        dict[str,list[list[int,str]]]: Same dictionary as input, filtered from unknown
    """
    # Instantiate the final dictionary, get the known mastery levels
    finalDict = {}
    knownKeys = set(masteryLevels.keys())
    
    # For each skill expertise set of each learner
    for learner, skillExpertisePairs in resumes.items():
        # Get each skill having known expertise
        filteredSkillExpertisePairs = list(filter(lambda x: x[1] in knownKeys, skillExpertisePairs))
        
        # Insert the new skill expertise set into the final dict, if and only if the learner have a remaining skill 
        if len(filteredSkillExpertisePairs) != 0:
            finalDict[learner] = filteredSkillExpertisePairs
    
    # Return the filtered dict
    return finalDict

def computeAllMetrics(resultDict:dict[str,dict[str,dict[str,list[float]]]], counts:list[int]) -> dict[str,dict[str,dict[str,tuple[float,float]]]]:
    """For each method and metrics, compute the weighted standard deviation and the mean.

    Args:
        resultDict (dict[str,dict[str,dict[str,list[float]]]]): The dict resulting from computation of NNACC and RMSE over fuzzification test.
        counts (list[int]): The counts of skills that were treated at each seed.

    Returns:
        dict[str,dict[str,dict[str,tuple[float,float]]]]: A dictionary aggregating the observations into weighted mean and standard deviation. 
    """
    # Instantiate the returned dict, vectorise the counts (weights)
    aggregatedDict = {}
    counts = np.array(counts)
    
    # For each methods (Gamma1, Weighted, etc.)
    for methodName, methodValues in resultDict.items():
        # Open a key in the new dict
        aggregatedDict[methodName] = {}
        
        # For each submethods (None, Gamma1, Linear, Log, Fixed, etc.)
        for fillingName, fillingValues in methodValues.items():
            # Open the corresponding key
            aggregatedDict[methodName][fillingName] = {}
            
            # For each associated metrics (NNACC, RMSE)
            for metricName, metricValues in fillingValues.items():
                # Open the key
                aggregatedDict[methodName][fillingName][metricName] = {}
                
                # Compute weighted mean and weighted std over RMSE and NNACC with number of treated skills per seed as weights.
                values = np.array(metricValues)
                aggregatedDict[methodName][fillingName][metricName]["mean"] = np.sum(values*counts)/np.sum(counts)
                aggregatedDict[methodName][fillingName][metricName]["std"] = np.sqrt(np.sum(counts*(values-aggregatedDict[methodName][fillingName][metricName]["mean"])**2)/np.sum(counts))
    
    # Return the metric dict
    return aggregatedDict

def dumpResults(resultMetricDict:dict, N:int, K:int, path:str ="out/fromMethodsConfidences.csv") -> None:
    """Function to dump the metric dict as a CSV.

    Args:
        resultMetricDict (dict): The dict of `computeAllMetrics`
        N (int): number of seeds
        K (int): Association rules threshold
        path (str, optional): The path of the CSV. Defaults to "out/onMethodsConfidences.csv".
    """
    # Instantiate the dictionary to transform
    formatedResult = {}
    
    # For each method (Association rules, taxonomy)
    for method, subMethod in resultMetricDict.items():
        # For each completion (None, Gamma, 0, Taxonomy, Fixed)
        for subMethodKey, metric in subMethod.items():
            
            # Flatten method and completion as a single key, then do the same for metric and aggregation
            formatedResult[f"{method}{subMethodKey}"] = {
                f"{metricName}_{aggregation}":value 
                for metricName, aggMetric in metric.items()
                for aggregation,value in aggMetric.items()
            } 
    
    # Dump a CSV with aggregation as columns and methods as row
    df = pd.DataFrame(formatedResult).T
    df[["N"]] = N
    df[["K"]] = K
    df.to_csv(path)

if __name__ == "__main__":
    
    # Load all the resumes and the mastery levels
    fuzzyMasteryLevelsAlt = loadMasteryLevels()
    resumes, *_ = loadResumes()
    
    # Remove unknowns from resumes
    resumes = removeUnknowns(resumes, fuzzyMasteryLevelsAlt)
    
    # Instantiate simple fuzzifiers
    ## Fixed fuzzifier (resumes)
    fixedFuzzifier = SimpleFuzzifier(fuzzyMasteryLevelsAlt)
    ## Taxonomy fuzzifier (resumes)
    taxonomyFuzzifier = NeighbourResumeFuzzifier(fuzzyMasteryLevelsAlt, pd.read_csv("data/taxonomy.csv"), te.LEVEL_COLS)
        
    # Instantiate complex fuzzifier
    ## Association rule fuzzifier (resumes)
    ### Instanciation
    weightedARFuzzifier = NeighbourResumeFuzzifier(fuzzyMasteryLevelsAlt, pd.read_csv("data/taxonomy.csv"), te.LEVEL_COLS)
    secondARFuzzifier = NeighbourResumeFuzzifier(fuzzyMasteryLevelsAlt, pd.read_csv("data/taxonomy.csv"), te.LEVEL_COLS)
    minARFuzzifier = NeighbourResumeFuzzifier(fuzzyMasteryLevelsAlt, pd.read_csv("data/taxonomy.csv"), te.LEVEL_COLS)
    
    # Fuzzify without unknown imputation (unknowns were already removed)
    fuzzified_resumes = fixedFuzzifier.fuzzify(resumes, unknownDefault=None)
    
    # Methods :
    methods = {
        "Gamma1":{"mode":"weightedLog2","gamma":1}, 
        "0":{"unknownDefault":0}, 
        "Fixed":{"unknownDefault":fuzzyMasteryLevelsAlt["beginner"]}, 
        "Linear":{"mode":"linear"}, 
        "Log":{"mode":"log2"}
    }
    
    # Global dict for the results
    resultDict = {
        "second":{key:{"RMSE":[], "NNACC":[]} for key in methods.keys()},
        "weighted": {key:{"RMSE":[], "NNACC":[]} for key in methods.keys()},
        "min": {key:{"RMSE":[], "NNACC":[]} for key in methods.keys()},
        "Fixed": {"None":{"RMSE":[], "NNACC":[]}},
        "Gamma1": {"None":{"RMSE":[], "NNACC":[]}},
        "Linear": {"None":{"RMSE":[], "NNACC":[]}},
        "Log": {"None":{"RMSE":[], "NNACC":[]}}
    }
    
    # Array of the known mastery levels
    knownMasteryLevels = np.array(list(fuzzyMasteryLevelsAlt.values()))
    
    #####  --- Benchmarks --- #####
    N = 100 # Number of seed
    K = 1 # Threshold for association rules
    
    # Instantiate the count array
    counts = []
    
    # For each seed
    for n in range(N):
        # Generate a training set and an evaluation set randomly with 70% training, based on the seed, do not save them
        training_resume, eval_resumes = generateTrainTestResumes_and_save(fuzzified_resumes, taxonomyFuzzifier, train_proportion=0.7, seed=n, save=False)
        
        # Compute association rules on training set
        weightedARFuzzifier.loadAssociationRuleDict(training_resume, "weighted")
        secondARFuzzifier.loadAssociationRuleDict(training_resume, "second") 
        minARFuzzifier.loadAssociationRuleDict(training_resume, "min")
        
        # Instantiate the intermediate dict storing partial computation of the metrics
        intermediateDict = {
            "second":{key:{"SE":[], "NN":[]} for key in methods.keys()},
            "weighted": {key:{"SE":[], "NN":[]} for key in methods.keys()},
            "min": {key:{"SE":[], "NN":[]} for key in methods.keys()},
            "Fixed": {"None":{"SE":[], "NN":[]}},
            "Gamma1": {"None":{"SE":[], "NN":[]}},
            "Linear": {"None":{"SE":[], "NN":[]}},
            "Log": {"None":{"SE":[], "NN":[]}}
        }
        
        # Set up a safe working environment over the evaluation resumes and start counting the number of treated skills
        workingResumes = deepcopy(eval_resumes)
        count = 0
        
        # For each learner in the evaluation set, extract its skill expertise set
        for learner, skillExpertisePairs in eval_resumes.items():
            # For each skill in the sorted (to guarantee right index comparison) skill-expertise set
            for index, skill in enumerate(sorted(skillExpertisePairs, key=lambda x: x[0])):
                # Add the skill to the counter, conserve the skills
                count += 1
                level = skill[1]
                
                # Sort the learner skill-expertise set in place and mask the skill
                workingResumes[learner] = list(sorted(workingResumes[learner], key=lambda x: x[0]))
                workingResumes[learner][index][1] = None
                
                # Take the current learner as the sole element to fuzzify (impute), this avoid fuzzifying the entire evaluation set at each pass 
                to_fuzzify = {learner:workingResumes[learner]}
                
                # Do all taxonomy based fuzzification/imputation (and fixed). That's despisable to do it this way instead of further loops, but at least it's readable
                fixedFuzzified = fixedFuzzifier.fuzzify(to_fuzzify, unknownDefault=fuzzyMasteryLevelsAlt["beginner"])
                gammaFuzzified = taxonomyFuzzifier.fuzzify(to_fuzzify, mode="weightedLog2", gamma=1)
                linearFuzzified = taxonomyFuzzifier.fuzzify(to_fuzzify, mode="linear")
                logFuzzified = taxonomyFuzzifier.fuzzify(to_fuzzify, mode="log2")
                
                # Ensure the fuzzification yield values between 0 and 1
                assert 0 <= fixedFuzzified[learner][index][1] <= 1
                assert 0 <= gammaFuzzified[learner][index][1] <= 1
                assert 0 <= linearFuzzified[learner][index][1] <= 1
                assert 0 <= logFuzzified[learner][index][1] <= 1

                # Compute Squared error for taxonomy based methods
                intermediateDict["Fixed"]["None"]["SE"].append(computeSingleSquaredError(level, fixedFuzzified[learner][index][1]))
                intermediateDict["Gamma1"]["None"]["SE"].append(computeSingleSquaredError(level, gammaFuzzified[learner][index][1]))
                intermediateDict["Linear"]["None"]["SE"].append(computeSingleSquaredError(level, linearFuzzified[learner][index][1]))
                intermediateDict["Log"]["None"]["SE"].append(computeSingleSquaredError(level, logFuzzified[learner][index][1]))
                
                # Compute Partial NNACC for taxonomy based methods
                intermediateDict["Fixed"]["None"]["NN"].append(computeSingleNeighbourAccuracy(level, fixedFuzzified[learner][index][1], knownMasteryLevels))
                intermediateDict["Gamma1"]["None"]["NN"].append(computeSingleNeighbourAccuracy(level, gammaFuzzified[learner][index][1], knownMasteryLevels))
                intermediateDict["Linear"]["None"]["NN"].append(computeSingleNeighbourAccuracy(level, linearFuzzified[learner][index][1], knownMasteryLevels))
                intermediateDict["Log"]["None"]["NN"].append(computeSingleNeighbourAccuracy(level, logFuzzified[learner][index][1], knownMasteryLevels))
               
                # Impute using association rules without loading the association matrix
                secondFuzzified = secondARFuzzifier.fuzzify(to_fuzzify, mode="associationRules", association="second", frequencyThreshold=K, loadARMatrix=False)
                weightedFuzzified = weightedARFuzzifier.fuzzify(to_fuzzify, mode="associationRules", association="weighted", frequencyThreshold=K, loadARMatrix=False)
                minFuzzified = minARFuzzifier.fuzzify(to_fuzzify, mode="associationRules", association="min", frequencyThreshold=K, loadARMatrix=False)
                
                # For each subimputation method (when no association rule apply, use taxonomy)
                for methodName, method in methods.items():
                    # Impute using 0 and fixed
                    if methodName in ["0", "Fixed"]:
                        finalSecondFuzzified = fixedFuzzifier.fuzzify(secondFuzzified, **method)
                        finalWeightedFuzzified = fixedFuzzifier.fuzzify(weightedFuzzified, **method)
                        finalMinFuzzified = fixedFuzzifier.fuzzify(minFuzzified, **method)
                    # Impute using taxonomy
                    else:
                        finalSecondFuzzified = taxonomyFuzzifier.fuzzify(secondFuzzified, **method)
                        finalWeightedFuzzified = taxonomyFuzzifier.fuzzify(weightedFuzzified, **method)
                        finalMinFuzzified = taxonomyFuzzifier.fuzzify(minFuzzified, **method)
                    
                    # Ensure the imputation is between 0 and 1
                    assert 0 <= finalSecondFuzzified[learner][index][1] <= 1
                    assert 0 <= finalWeightedFuzzified[learner][index][1] <= 1
                    assert 0 <= finalMinFuzzified[learner][index][1] <= 1
                    
                    # Compute Squared Error and Partial NNACC for AR
                    intermediateDict["second"][methodName]["SE"].append(computeSingleSquaredError(level, finalSecondFuzzified[learner][index][1]))
                    intermediateDict["weighted"][methodName]["SE"].append(computeSingleSquaredError(level, finalWeightedFuzzified[learner][index][1]))
                    intermediateDict["min"][methodName]["SE"].append(computeSingleSquaredError(level, finalMinFuzzified[learner][index][1]))
                    intermediateDict["second"][methodName]["NN"].append(computeSingleNeighbourAccuracy(level, finalSecondFuzzified[learner][index][1], knownMasteryLevels))
                    intermediateDict["weighted"][methodName]["NN"].append(computeSingleNeighbourAccuracy(level, finalWeightedFuzzified[learner][index][1], knownMasteryLevels))
                    intermediateDict["min"][methodName]["NN"].append(computeSingleNeighbourAccuracy(level, finalMinFuzzified[learner][index][1], knownMasteryLevels)) 

                # Restore the skill expertise as it was before
                workingResumes[learner][index][1] = level
        
        # For each seed, inform the user and conserve the number of skills treated in this pass.
        print(f"{n+1}/{N}")
        counts.append(count)
        
        # For each AR Method, compute RMSE and NNACC in line
        for methodName in methods.keys():
            resultDict["second"][methodName]["RMSE"].append((sum(intermediateDict["second"][methodName]["SE"])/count)**0.5)
            resultDict["weighted"][methodName]["RMSE"].append((sum(intermediateDict["weighted"][methodName]["SE"])/count)**0.5)
            resultDict["min"][methodName]["RMSE"].append((sum(intermediateDict["min"][methodName]["SE"])/count)**0.5)
            resultDict["second"][methodName]["NNACC"].append(sum(intermediateDict["second"][methodName]["NN"])/count)
            resultDict["weighted"][methodName]["NNACC"].append(sum(intermediateDict["weighted"][methodName]["NN"])/count)
            resultDict["min"][methodName]["NNACC"].append(sum(intermediateDict["min"][methodName]["NN"])/count)
            
            # Check that current RMSE and NNACC are between 0 and 1
            assert 0 <= resultDict["second"][methodName]["RMSE"][-1] <= 1 and 0 <= resultDict["second"][methodName]["NNACC"][-1] <= 1
            assert 0 <= resultDict["weighted"][methodName]["RMSE"][-1] <= 1 and 0 <= resultDict["weighted"][methodName]["NNACC"][-1] <= 1
            assert 0 <= resultDict["min"][methodName]["RMSE"][-1] <= 1 and 0 <= resultDict["min"][methodName]["NNACC"][-1] <= 1
        
        # Compute RMSE for taxonomy
        resultDict["Fixed"]["None"]["RMSE"].append((sum(intermediateDict["Fixed"]["None"]["SE"])/count)**0.5)
        resultDict["Gamma1"]["None"]["RMSE"].append((sum(intermediateDict["Gamma1"]["None"]["SE"])/count)**0.5)
        resultDict["Linear"]["None"]["RMSE"].append((sum(intermediateDict["Linear"]["None"]["SE"])/count)**0.5)
        resultDict["Log"]["None"]["RMSE"].append((sum(intermediateDict["Log"]["None"]["SE"])/count)**0.5)
        
        # Compute NNACC for taxonomy
        resultDict["Fixed"]["None"]["NNACC"].append(sum(intermediateDict["Fixed"]["None"]["NN"])/count)
        resultDict["Gamma1"]["None"]["NNACC"].append(sum(intermediateDict["Gamma1"]["None"]["NN"])/count)
        resultDict["Linear"]["None"]["NNACC"].append(sum(intermediateDict["Linear"]["None"]["NN"])/count)
        resultDict["Log"]["None"]["NNACC"].append(sum(intermediateDict["Log"]["None"]["NN"])/count)
        
        # Assert all are between 0 and 1
        assert 0 <= resultDict["Fixed"]["None"]["RMSE"][-1] <= 1 and 0 <= resultDict["Fixed"]["None"]["NNACC"][-1] <= 1
        assert 0 <= resultDict["Gamma1"]["None"]["RMSE"][-1] <= 1 and 0 <= resultDict["Gamma1"]["None"]["NNACC"][-1] <= 1
        assert 0 <= resultDict["Linear"]["None"]["RMSE"][-1] <= 1 and 0 <= resultDict["Linear"]["None"]["NNACC"][-1] <= 1
        assert 0 <= resultDict["Log"]["None"]["RMSE"][-1] <= 1 and 0 <= resultDict["Log"]["None"]["NNACC"][-1] <= 1

        # Save the results at frequent steps
        if (n % 10) == 0:
            dumpResults(computeAllMetrics(resultDict, counts), n, K, f"out/fromMethodsK{K}Confidences.csv")
    
    # Save the final steps/
    print("Finished")
    dumpResults(computeAllMetrics(resultDict, counts), N, K, f"out/fromMethodsK{K}Confidences.csv")
    