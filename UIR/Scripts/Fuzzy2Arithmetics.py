import numpy as np
import warnings
from numba import njit
#from . import helperBenchmark as hb

##### FROM SCRATCH AGAIN #####
def triangleAdd(t1:np.ndarray[float], t2:np.ndarray[float]) -> np.ndarray[float]:
    """Add two triangles together (batch allowed).
    Let `t1 = <e1, cl1, cr1>`, `t2 = <e2, cl2, cr2>`. Addition of `t1 + t2` is defined as: `<e1+e2, cl1+cl2, cr1+cr2>`.
    Where `cli` is the dispersion to the left, `cri` to the right and `ei` the main expertise.

    Args:
        t1 (np.ndarray[float]): `b` triangles packed in the shape `(b,3)`
        t2 (np.ndarray[float]): `b'` triangles packed in the shape `(b',3)`. Note that b and b' must be broadcastable

    Returns:
        np.ndarray[float]: An array of shape `(max(b,b'),3)`, containing the addition of the broadcasted triangles
    """
    return t1 + t2

def triangleSub(t1:np.ndarray[float], t2:np.ndarray[float]) -> np.ndarray[float]:
    """Subtract two triangles together (batch allowed).
    Let `t1 = <e1, cl1, cr1>`, `t2 = <e2, cl2, cr2>`. Subtraction of `t1 - t2` is defined as: `<e1-e2, cl1+cr2, cr1+cl2>`.
    Where `cli` is the dispersion to the left, `cri` to the right and `ei` the main expertise.

    Args:
        t1 (np.ndarray[float]): `b` triangles packed in the shape `(b,3)`
        t2 (np.ndarray[float]): `b'` triangles packed in the shape `(b',3)`. Note that b and b' must be broadcastable

    Returns:
        np.ndarray[float]: An array of shape `(max(b,b'),3)`, containing the subtraction of the broadcasted triangles
    """
    E1, CL1, CR1 = t1.T
    E2, CL2, CR2 = t2.T
    return np.column_stack((E1-E2, CL1+CR2, CR1+CL2))

def triangleMul(t1:np.ndarray[float], t2:np.ndarray[float]) -> np.ndarray[float]:
    """Multiply two triangles together (batch allowed).
    Let `t1 = <e1, cl1, cr1>`, `t2 = <e2, cl2, cr2>`. Let `v = {(e1-cl1)*(e2-cl2), (e1-cl1)*(e2+cr2), (e1+cr1)*(e2-cl2), (e1+cr1)*(e2+cr2)}`, then the 
    multiplication of `t1 * t2` is defined as: `<e1*e2, e1*e2-min(v), max(v)-e1*e2>`.
    Where `cli` is the dispersion to the left, `cri` to the right and `ei` the main expertise.

    Args:
        t1 (np.ndarray[float]): `b` triangles packed in the shape `(b,3)`
        t2 (np.ndarray[float]): `b'` triangles packed in the shape `(b',3)`. Note that b and b' must be broadcastable

    Returns:
        np.ndarray[float]: An array of shape `(max(b,b'),3)`, containing the multiplication of the broadcasted triangles
    """
    # Get first triangle and compute absolute values
    E1, CL1, CR1 = t1.T
    L1, R1 = E1 - CL1, E1 + CR1 
    
    # Get second triangle and compute absolute values
    E2, CL2, CR2 = t2.T
    L2, R2 = E2 - CL2, E2 + CR2
    
    # Compute nu
    nu = np.column_stack((L1*L2, L1*R2, R1*L2, R1*R2))
    numin = np.min(nu, axis=1)
    numax = np.max(nu, axis=1)
    
    # Compute E1*E2
    EMUL = E1*E2 
    
    # Make the multiplication
    return np.column_stack((EMUL, EMUL-numin, numax-EMUL))

def triangleDiv(t1:np.ndarray[float], t2:np.ndarray[float]) -> np.ndarray[float]:
    """Divide two triangles together (batch allowed).
    Let `t1 = <e1, cl1, cr1>`, `t2 = <e2, cl2, cr2>`. Let `v = {(e1-cl1)/(e2-cl2), (e1-cl1)/(e2+cr2), (e1+cr1)/(e2-cl2), (e1+cr1)/(e2+cr2)}`, then the 
    division of `t1 / t2` is defined as: `<e1/e2, e1/e2-min(v), max(v)-e1/e2>`.
    Where `cli` is the dispersion to the left, `cri` to the right and `ei` the main expertise.

    Args:
        t1 (np.ndarray[float]): `b` triangles packed in the shape `(b,3)`
        t2 (np.ndarray[float]): `b'` triangles packed in the shape `(b',3)`. Note that b and b' must be broadcastable

    Returns:
        np.ndarray[float]: An array of shape `(max(b,b'),3)`, containing the division of the broadcasted triangles
    ## Warning
        **1. `e2` must be different to zero.**
        **2. If a denominator is zero, fallback to other denominator in `v`**
        **3. If all denominator are zero then `e2` is equal to zero. Don't test your luck, dividing by zero is unmanageable here**
    
    """
    # Get first triangle and compute absolute values
    E1, CL1, CR1 = t1.T
    L1, R1 = E1 - CL1, E1 + CR1 
    
    # Get second triangle and compute absolute values
    E2, CL2, CR2 = t2.T
    L2, R2 = E2 - CL2, E2 + CR2
    
    # Get the mask of zero divisor
    L2_ZERO_MASK = L2==0
    R2_ZERO_MASK = R2==0
    
    with warnings.catch_warnings():
        # Avoid warning due to nan and zeros
        warnings.filterwarnings("ignore",message="divide by zero encountered in divide",category=RuntimeWarning)
        warnings.filterwarnings("ignore",message="All-NaN slice encountered",category=RuntimeWarning)
        warnings.filterwarnings("ignore",message="invalid value encountered in divide",category=RuntimeWarning)

        # Compute the central division
        EDIV = E1/E2
        
        # Compute nu as all and specific in case of zero denominator
        nu = np.column_stack((L1/L2, L1/R2, R1/L2, R1/R2))
        nu_l = nu[:,[0,2]]
        nu_r = nu[:,[1,3]]
        
        # Compute CLD, adapt the computation to the constraint of each triangles
        CLD = EDIV - np.nanmin(nu, axis=1)
        CLD[L2_ZERO_MASK] = EDIV[L2_ZERO_MASK] - np.nanmin(nu_r, axis=1)[L2_ZERO_MASK]
        CLD[R2_ZERO_MASK] = EDIV[R2_ZERO_MASK] - np.nanmin(nu_l, axis=1)[R2_ZERO_MASK]
        
        # Do same for CRD
        CRD = np.nanmax(nu, axis=1) - EDIV
        CRD[L2_ZERO_MASK] = np.nanmax(nu_r, axis=1)[L2_ZERO_MASK] - EDIV[L2_ZERO_MASK]
        CRD[R2_ZERO_MASK] = np.nanmax(nu_l, axis=1)[R2_ZERO_MASK] - EDIV[R2_ZERO_MASK]
        
        # Ensure we do not end up with negative confidence. If it happen, switch confidence to the other side and keep the maximum. Put 0 in place of negative expertise.
        CLDRet, CRDRet = CLD.copy(), CRD.copy()
        
        # Make the update 
        CLDRet = np.maximum(CLD, 0)
        CRDRet = np.maximum(CRD, 0)

        # Switch the dispersion
        CLDRet = np.where(CRD < 0, np.maximum(CLD, np.abs(CRD)), CLDRet)
        CRDRet = np.where(CLD < 0, np.maximum(CRD, np.abs(CLD)), CRDRet)
        
    # Return the triangles
    return np.column_stack((EDIV, CLDRet, CRDRet))

# VERIFIED
def InclusionDegree(learner: np.ndarray[float], jobs: np.ndarray[float]) -> np.ndarray[float]:
    # Provider
    ep  = learner[:, :, 0] # Learner expertise (1,#S)
    clp = learner[:, :, 1] # Learner left confidence (1,#S)
    crp = learner[:, :, 2] # Learner right confidence (1,#S)

    # Requirement
    er = jobs[:, :, 0] # Requirement expertise for each job and skills (#J,#S)
    cr = jobs[:, :, 1] # Requirement confidence for each job and skills (#J,#S)

    # Areas of the learner expertise
    Xp = (clp + crp) / 2

    # Initialise the object to return
    out = np.empty((max(ep.shape[0], er.shape[0]), er.shape[1]), dtype=float)
    
    # Initialise some operations to avoid recomputing
    left = ep - clp
    right = ep + crp
    

    ##### FULL DISJUNCTION CASE (put disjunction to 0)
    fullDisjunctionMask = right < cr
    out[fullDisjunctionMask] = 0

    ##### FULL INCLUSION CASE (put inclusion to 1)
    fullInclusionMask = (left >= cr) & (ep >= er)
    out[fullInclusionMask] = 1

    # Remaining is the mask to avoid modifying twice the same area
    remaining = ~(fullDisjunctionMask | fullInclusionMask)

    # Early Exit if not any job was found
    if not np.any(remaining):
        return out

    ##### HELPER FUNCTIONS (error environment to handle division by zero error)
    with np.errstate(divide="ignore", invalid="ignore"):
        R = lambda x: (x - cr) / (er - cr) # Requirement Ramp function
        P1 = lambda x: 1 + (x - ep) / clp # Provider triangle left function
        P2 = lambda x: 1 - (x - ep) / crp # Provider triangle right function

        # Compute intersection
        ix1 = (clp*er + cr*ep - er*ep) / (cr + clp - er)
        ix2 = (crp*er - cr*ep + ep*er) / (crp - cr + er)

    # Mask to handle ix1 undefined behaviour
    undef = (cr + clp - er) == 0

    ##### DEGENERATE TRIANGLE CASE (no width)
    degenerateTriMask = remaining & (Xp == 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        out[degenerateTriMask] = R(ep)[degenerateTriMask]

    # Remove degenerate case from remaining
    remaining &= ~(Xp == 0)

    ##### FULL STEP CASE
    fullStepMask = remaining & (cr == er)

    # Do not perform computation if no step case exists
    if np.any(fullStepMask):
        ## Compute provider OUT and provider IN subcase masks
        outProviderMask = fullStepMask & (ep <= er)
        inProviderMask = fullStepMask & (ep > er)

        # Initialise the results
        integral = np.zeros_like(out)

        # OUT case, then IN case
        with np.errstate(divide="ignore", invalid="ignore"):
            integral[outProviderMask] = ((right - ix2) * P2(ix2) / 2)[outProviderMask]
            integral[inProviderMask] = ((P1(ix1) * (ep - ix1) + right - ix1) / 2)[inProviderMask]

        # Compute the inclusion
        with np.errstate(divide="ignore", invalid="ignore"):
            out[fullStepMask] = (integral / Xp)[fullStepMask]

    # Remove full step from remaining
    remaining &= ~(cr == er)

    ##### PHANTOM CASE (Right, Left and Parallel)
    phantomMask = (remaining & (undef | (ix1 <= np.minimum(left, cr)) | (ix1 >= er)))

    # Compute the results only if phantoms cases exists
    if np.any(phantomMask):
        with np.errstate(divide="ignore", invalid="ignore"):
            integral = R(ix2) * (right - cr) / 2
            out[phantomMask] = (integral / Xp)[phantomMask]

    # Remove phantoms from remaining
    remaining &= ~phantomMask

    ##### NON PHANTOM REQUIREMENT FIRST
    reqFirstMask = remaining & (cr <= left)
        
    # Computation iff this case exists
    if np.any(reqFirstMask):
        with np.errstate(divide="ignore", invalid="ignore"):
            integral = (R(ix1) * (clp - ep + ix2) + R(ix2) * (right - ix1)) / 2
            out[reqFirstMask] = (integral / Xp)[reqFirstMask]

    # Remove non phantom requirement first from remaining
    remaining &= ~reqFirstMask

    ##### NON PHANTOM PROVIDER FIRST
    provFirstMask = remaining

    # Computation iff this case exists
    if np.any(provFirstMask):
        with np.errstate(divide="ignore", invalid="ignore"):
            integral = (R(ix1) * (ep - cr) + right - ix1) / 2
            out[provFirstMask] = (integral / Xp)[provFirstMask]

    # Return the matrix of inclusions for each corresponding pair of skills requirement and provide
    return out

# Not used in the current implementation
def minimumInclusionDegree(learner:np.ndarray[float], jobs:np.ndarray[float], inverted:bool = False) -> np.ndarray[float]:
    if not inverted:
        return InclusionDegree(learner, jobs).min(axis=1)
    return InvertedInclusionDegree(learner, jobs).min(axis=1)

# Not used in the current implementation
def mirrorTriangle(triangle:np.ndarray[float]) -> np.ndarray[float]:
    out = np.empty_like(triangle)
    out[0] = 1 - triangle[0]
    out[1] = triangle[2]
    out[2] = triangle[1]
    return out

# VERIFIED
def mirrorTriangle2(triangles:np.ndarray[float]) -> np.ndarray[float]:
    # Initialise the results
    out = np.empty_like(triangles)
    
    # Mirror the central value
    out[:,:,0] = 1 - triangles[:,:,0]
    
    # Swap the dispersions
    out[:,:,1] = triangles[:,:,2]
    out[:,:,2] = triangles[:,:,1]
    return out

# VERIFIED (Since all position are absolute, we can just mirror them as is)
def mirrorRamp(ramp:np.ndarray[float]) -> np.ndarray[float]:
    return 1 - ramp

# VERIFIED (Work because the mirrors transfers the problems into simple InclusionDegree and ensure equivalent results.)
def InvertedInclusionDegree(learner: np.ndarray[float], providers: np.ndarray[float]) -> np.ndarray[float]:
    return InclusionDegree(mirrorTriangle2(learner), mirrorRamp(providers))

# VERIFIED
def DeltaRampTriangle(jobs:np.ndarray[float], learner:np.ndarray[float]) -> np.ndarray[float]:
    # Provider
    ep  = learner[None, :, 0] # Learner expertise (1,#S)
    clp = learner[None, :, 1] # Learner left confidence (1,#S)
    crp = learner[None, :, 2] # Learner right confidence (1,#S)

    # Requirement
    er = jobs[:, :, 0] # Requirement expertise for each job and skills (#J,#S)
    cr = jobs[:, :, 1] # Requirement confidence for each job and skills (#J,#S)
    
    # Computation
    x1 = np.where(er-ep-crp<0, 0, er-ep-crp)
    x2 = np.where(er-ep<0, 0, er-ep)
    x3 = np.where(cr-ep+clp<0, 0, er-ep+clp)
    
    # Sort
    X = np.sort(np.stack((x1, x2, x3), axis=2), axis=2)
    
    # Reconstitute triangles
    return np.stack((X[:,:,1], X[:,:,1]-X[:,:,0], X[:,:,2]-X[:,:,1]), axis=2)

# VERIFIED
def DeltaTriangleTriangle(training:np.ndarray[float], subdelta:np.ndarray[float]) -> np.ndarray[float]:
    # Training Provider
    et  = training[None, :, 0] # Training expertise (1,#S)
    clt = training[None, :, 1] # Training left confidence (1,#S)
    crt = training[None, :, 2] # Training right confidence (1,#S)
    
    # SubDelta Provider
    ed  = subdelta[:, :, 0] # Sub Delta expertise (#J, #S)
    cld = subdelta[:, : ,1] # Sub Delta left confidence (#J, #S)
    crd = subdelta[:, :, 2] # Sub Delta right confidence (#J, #S)
    
    x1 = np.maximum(0, et+crt-ed-crd)
    x2 = np.maximum(0, et-ed)
    x3 = np.maximum(0, et-clt-ed+cld)
    
    # Sort
    X = np.sort(np.stack((x1, x2, x3), axis=2), axis=2)
    
    # Reconstitute triangles
    return np.stack((X[:,:,1], X[:,:,1]-X[:,:,0], X[:,:,2]-X[:,:,1]), axis=2)

# VERIFIED
def TriangleUnion(courseAcquire:np.ndarray[float], learner:np.ndarray[float]) -> np.ndarray[float]:
    # Get Informations on triangle 1 and compute absolute positions
    ep1 = courseAcquire[:,0]
    l1 = ep1-courseAcquire[:,1]
    r1 = ep1+courseAcquire[:,2]
    
    # Get Information on triangle 2 and compute absolute positions
    ep2 = learner[:,0]
    l2 = ep2-learner[:,1]
    r2 = ep2+learner[:,2]
    
    # Get the maximum for each points of the triangle and sort to recreare the triangles
    z = np.sort(np.stack((np.maximum(ep1, ep2), np.maximum(l1,l2), np.maximum(r1,r2)), axis=1), axis=1)
    
    # Reconstruct the triangle
    epz = z[:,1]
    clz = epz-z[:,0]
    crz = z[:,2]-epz
    return np.column_stack((epz,clz,crz))

# VERIFIED
def TrianglesToRamps(triangles:np.ndarray[float], inverted:bool = False) -> np.ndarray[float]:
    # Get main expertise
    ep  = triangles[None, :, 0] # Triangles expertise (1,#S)
    
    # If not inverted, provide left-right increasing ramp
    if not inverted:
        clp = triangles[None, :, 1] # Triangles left confidence (1,#S)
        return np.stack((ep, ep-clp), axis=2) #(1,#S,2)
    
    # If inverted, get left-right decreasing ramp
    crp = triangles[None, :, 2]
    return np.stack((ep, ep+crp), axis=2)

# Not used in the current implementation
def TrianglesToRamps2(triangles:np.ndarray[float], inverted:bool = False) -> np.ndarray[float]:
    ep = triangles[:,:,0] # Triangle expertise (#J, #S)
    if not inverted:
        clp = triangles[:,:,1] # Triangle left confidence (#J, #S)
        return np.stack((ep, ep-clp), axis=2)
    crp = triangles[:,:,2]
    return np.stack((ep, ep+crp), axis=2)

# Not used in the current implementation
def TrianglesSum(triangles:np.ndarray[float]) -> np.ndarray[float]:
    return triangles.sum(axis=0)

# VERIFIED
def TriangleDivision(t1:np.ndarray[float], t2:np.ndarray[float]) -> np.ndarray[float]:
    # If both confidence are undefined, then result is just the division of expertises
    if t2[1] == 0 and t2[2] == 0:
        return np.array([t1[0]/t2[0], 0, 0])
    # If clp is undefined, proceed without the corresponding value and set clp to 0
    elif t2[1] == 0:
        return np.array([t1[0]/t2[0], 0, max(t1[1]/t2[2], t1[2]/t2[2])])
    # If crp is undefined, proceed without the corresponding value and set crp to 0
    elif t2[2] == 0:
        return np.array([t1[0]/t2[0], min(t1[1]/t2[1], t1[2]/t2[1]), 0])
    # Otherwise, proceed with classical division
    else:
        vals = {t1[1]/t2[1], t1[1]/t2[2], t1[2]/t2[1], t1[2]/t2[2]}
        return np.array([t1[0]/t2[0], min(vals), max(vals)])

# VERIFIED
def TriangleScalarAddition(t1:np.ndarray[float], t2:float) -> np.ndarray[float]:
    return np.array([t1[0]+t2, t1[1], t1[2]])

# VERIFIED
def TriangleScalarMultiplication(t1:np.ndarray[float], m:float) -> np.ndarray[float]:
    # Get central expertise and absolute position of the triangle
    x = t1[0]
    ul = x-t1[1]
    ur = x+t1[2]
    
    # Get new expertise
    mx = m*x
    vals = {m*ul, m*ur}
    
    # Apply classical formula for multiplication
    return np.array([mx, mx-min(vals), max(vals)-mx])

# Not used in the current implementation
def ClipTriangle(triangles:np.ndarray[float], ep_clip:list[float] = [0,1]) -> np.ndarray[float]:
    ep = triangles[:,0].clip(*ep_clip)
    clp = np.where(triangles[:,1]>ep, ep, triangles[:,1])
    crp = np.where(triangles[:,2]>1-ep, 1-ep, triangles[:,2])
    return np.column_stack((ep, clp, crp))

# VERIFIED
def TriangleCentroidDefuzzification(triangle:np.ndarray[float]) -> np.ndarray[float]:
    # Get the triangle information
    et = triangle[0]
    L = et - triangle[1]
    R = et + triangle[2]
    
    # Return the centroid from the absolute positions
    return (et + L + R)/3

# Not used in the current implementation
def RampSum(ramps:np.ndarray[float]) -> np.ndarray[float]:
    er = ramps.sum(axis=0)[:,0]
    cr = er-(ramps[:,:,0]-ramps[:,:,1]).sum(axis=0)
    return np.column_stack((er, cr))

# Not used in the current implementation
def ClipRamp(ramps:np.ndarray[float], clip:list[float] = [0,1]) -> np.ndarray[float]:
    er = ramps[:,0].clip(*clip)
    cr = ramps[:,1].clip(*clip)
    return np.column_stack((er,cr)) 

# VERIFIED
def fuzzyRequirementFractionalMatch(learner:np.ndarray[float], requirements:np.ndarray[float]) -> np.ndarray[float]:
    # Provider
    ep  = learner[:, :, 0] # Learner expertise (1,#S)
    elp = ep - learner[:, :, 1] # Learner left expertise (1,#S)
    erp = ep + learner[:, :, 2] # Learner right expertise (1,#S)
    
    # Requirement
    er = requirements[:, :, 0] # Requirement expertise for each courses and skills (#C,#S)
    cr = requirements[:, :, 1] # Requirement confidence for each courses and skills (#C,#S)
    
    # Initialise the object to return
    out = np.empty((max(ep.shape[0], er.shape[0]), er.shape[1], 3), dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        out[:,:,0] = np.where(er!=0, np.minimum(1,ep/er), 1)
        out[:,:,1] = np.where(cr!=0, np.minimum(1,elp/cr), 1)
        out[:,:,2] = np.where(er!=0, np.minimum(1,erp/er), 1)
    
    # Return centroid Defuzzification
    return out.sum(axis=2)/3

# VERIFIED  
def fuzzyProvideFractionalMatch(learnerRamp:np.ndarray[float], prov:np.ndarray[float]) -> np.ndarray[float]:
    # Learner as ramp
    er = learnerRamp[:,:,0]
    cr = learnerRamp[:,:,1]
    
    # Provider as triangle
    ep = prov[:,:,0]
    elp = ep - prov[:,:,1]
    erp = ep + prov[:,:,2]
    
    # Initialise the object to return
    out = np.empty((max(ep.shape[0], er.shape[0]), er.shape[1], 3), dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        out[:,:,0] = np.where(ep!=0, np.minimum(1,er/ep), 1)
        out[:,:,1] = np.where(elp!=0, np.minimum(1,er/elp), 1)
        out[:,:,2] = np.where(erp!=0, np.minimum(1,cr/erp), 1)
    
    # Return centroid Defuzzification
    return out.sum(axis=2)/3

# VERIFIED
@njit(cache=True)
def _nb_fuzzyRequirementFractionalMatch(learner:np.ndarray[float], requirements:np.ndarray[float]) -> np.ndarray[float]:
    # Retrieve shapes
    L = learner.shape[0]
    S = learner.shape[1]
    R = requirements.shape[0]
    N = L if L > R else R
    
    out = np.empty((N,S), dtype=float)
    
    for n in range(N):
        # Manage index to avoid out of range
        l = 0 if L == 1 else n
        r = 0 if R == 1 else n
        for s in range(S):
            # Retrieve the skill expertise state
            ep  = learner[l, s, 0]
            elp = ep - learner[l, s, 1]
            erp = ep + learner[l, s, 2]

            # Retrieve the requirements expertise state
            er = requirements[r, s, 0]
            cr = requirements[r, s, 1]
            
            # For the fractional match delta
            ed = ep/er if ep < er and er != 0 else 1
            edl = elp/cr if elp < cr and cr != 0 else 1
            edr = erp/er if erp < er and er != 0 else 1
            out[n,s] = (ed+edl+edr)/3
        
    return out

# VERIFIED
@njit(cache=True)
def _nb_fuzzyProvideFractionalMatch(learnerRamp:np.ndarray[float], prov:np.ndarray[float]) -> np.ndarray[float]:
    # Retrieve shapes
    L = learnerRamp.shape[0]
    S = learnerRamp.shape[1]
    P = prov.shape[0]
    N = L if L > P else P
    
    out = np.empty((N,S), dtype=float)
    
    for n in range(N):
        # Manage index to avoid out of range
        l = 0 if L == 1 else n
        p = 0 if P == 1 else n
        for s in range(S):
            # Retrieve the skill expertise state
            ep  = prov[p, s, 0]
            elp = ep - prov[p, s, 1]
            erp = ep + prov[p, s, 2]

            # Retrieve the requirements expertise state
            er = learnerRamp[l, s, 0]
            cr = learnerRamp[l, s, 1]
            
            # For the fractional match delta
            ed = er/ep if er < ep and ep != 0 else 1
            edl = er/elp if er < elp and elp != 0 else 1
            edr = cr/erp if cr < erp and erp != 0 else 1
            out[n,s] = (ed+edl+edr)/3
    return out

# Not used in the current implementation
@njit(inline="always")
def _nb_R(x:float, er:float, cr:float) -> float:
    return (x - cr) / (er - cr)

# Not used in the current implementation
@njit(inline="always")
def _nb_P1(x:float, ep:float, clp:float) -> float:
    return 1.0 + (x - ep) / clp

# Not used in the current implementation
@njit(inline="always")
def _nb_P2(x:float, ep:float, crp:float) -> float:
    return 1.0 - (x - ep) / crp

# Not used in the current implementation
@njit(cache=True)
def _nb_InclusionDegree(learner:np.ndarray[float], jobs:np.ndarray[float]) -> np.ndarray[float]:
    # Retrieve shapes
    J = jobs.shape[0]
    L = learner.shape[0]
    S = jobs.shape[1]
    N = L if L > J else J
    
    # Initialise out
    out = np.empty((N, S), dtype=float)

    # For each job and subsequent skill
    for n in range(N):
        # Manage index to avoid out of range
        l = 0 if L == 1 else n
        j = 0 if J == 1 else n
        for s in range(S):
            # Retrieve the skill expertise state
            ep  = learner[l, s, 0]
            clp = learner[l, s, 1]
            crp = learner[l, s, 2]

            # Retrieve the job expertise state
            er = jobs[j, s, 0]
            cr = jobs[j, s, 1]

            # Compute area of main triangle
            Xp = (clp + crp) / 2

            # Variables to avoid recomputation
            left  = ep - clp
            right = ep + crp

            # Full disjunction
            if right < cr:
                out[n, s] = 0.0
                continue

            # Full inclusion
            if left >= cr and ep >= er:
                out[n, s] = 1.0
                continue

            # Degenerate triangle
            if Xp == 0.0:
                out[n, s] = _nb_R(ep, er, cr)
                continue

            # Step case
            if cr == er:
                # OUT CASE
                if ep <= er:
                    ix2 = (crp*er - cr*ep + ep*er) / (crp - cr + er)
                    integral = ((right - ix2) * _nb_P2(ix2, ep, crp)) / 2
                # IN CASE
                else:
                    ix1 = (clp*er + cr*ep - er*ep) / (cr + clp - er)
                    integral = (_nb_P1(ix1, ep, clp) * (ep - ix1) + right - ix1) / 2

                out[n, s] = integral / Xp
                continue
            
            # Phantom Case
            undef = (cr + clp - er) == 0
            if not undef:
                ix1 = (clp*er + cr*ep - er*ep) / (cr + clp - er)
            ix2 = (crp*er - cr*ep + ep*er) / (crp - cr + er)
            if undef or ix1 <= min(left, cr) or ix1 >= er:
                integral = _nb_R(ix2, er, cr) * (right - cr) / 2
                out[n, s] = integral / Xp
                continue
            
            # Non Phantom Requirement First
            if cr <= left:
                integral = (_nb_R(ix1, er, cr) * (clp - ep + ix2) + _nb_R(ix2, er, cr) * (right - ix1)) / 2
                out[n, s] = integral / Xp
                continue
            
            # Non Phantom Provider First
            integral = ((_nb_R(ix1, er, cr) * (ep - cr)) + right - ix1) / 2
            out[n, s] = integral / Xp
    return out

# Not used in the current implementation
@njit(cache=True)
def _nb_InvertedInclusionDegree(learner:np.ndarray[float], jobs:np.ndarray[float]) -> np.ndarray[float]:
    invertedLearner = np.empty_like(learner)
    invertedLearner[:,:,0] = 1 - learner[:,:,0]
    invertedLearner[:,:,1] = learner[:,:,2]
    invertedLearner[:,:,2] = learner[:,:,1]
    return _nb_InclusionDegree(invertedLearner, 1-jobs)

class TriangleTestManager:
    testsCompletion = {}
        
    def __init__(self, test_name = None, ANSWER = None):
        self.test_name, self.ANSWER = test_name, ANSWER
        self.response = None
        
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_value, exc_traceback):
        if exc_type is not None:
            print(f"\n-----\n{self.test_name}:\n")
            print(f"Exception type: {exc_type}")
            print(f"Exception: {exc_value}")
            TriangleTestManager.testsCompletion[self.test_name] = "REJECT"
            return True
        if self.response is None:
            TriangleTestManager.testsCompletion[self.test_name] = "UNREGISTERED"
            return True
            
        try:
            assert np.allclose(self.response, self.ANSWER, equal_nan=True), f"""\n-----\n{self.test_name}\nAnswer (real):\n{self.ANSWER}\nResponse:\n{self.response}"""
        except Exception as e:
            TriangleTestManager.testsCompletion[self.test_name] = "REJECT"
            print(e)
        else:
            TriangleTestManager.testsCompletion[self.test_name] = "PASS"
        return True
    
    def printSummary(self):
        print(f"\n-----\nResponse Summary:\n")
        for key, value in TriangleTestManager.testsCompletion.items():
            print(f"{key}: {value}")
        print(f"\n-----\n")


if __name__ == "__main__":
    # (1st skill) Fully Disjoint [OK] 
    # (2nd skill) Fully Included [OK]
    # (3rd skill) Phantom Intersection (left) [OK]
    # (4th skill) Phantom Intersection (right) [OK]
    # (5th skill) Phantom Intersection (none) [OK]
    # (6th skill) Partial Inclusion (Requirement First) [OK]
    # (7th skill) Partial Inclusion (Provider First) [OK]
    # (8th skill) Partial Inclusion (Full Step, Provider Max out) [OK]
    # (9th skill) Partial Inclusion (Full Step, Provider Max in) [OK]
    # (10th skill) Partial Inclusion (Crisp Provider Max Out) [OK]
    # (11th job) INCLUSION FOR EVERYTHING
    learner_expertise = np.array([0.15, 0.70, 0.35, 0.50, 0.50, 0.50, 0.70, 0.55, 0.65, 0.50]) 
    learner_left =      np.array([0.10, 0.10, 0.10, 0.35, 0.30, 0.10, 0.50, 0.50, 0.50, 0.00])
    learner_right =     np.array([0.10, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10, 0.00])
  
    job_expertise =     np.array([
                                [0.60, 0.60, 0.60, 0.60, 0.60, 0.60, 0.60, 0.60, 0.60, 0.60],  # (1st skill) Fully Disjoint
                                [0.60, 0.60, 0.60, 0.60, 0.60, 0.60, 0.60, 0.60, 0.60, 0.60],  # (2nd skill) Fully Included
                                [0.60, 0.60, 0.60, 0.60, 0.60, 0.60, 0.60, 0.60, 0.60, 0.60],  # (3rd skill) Phantom Intersection (left)
                                [0.60, 0.60, 0.60, 0.60, 0.60, 0.60, 0.60, 0.60, 0.60, 0.60],  # (4th skill) Phantom Intersection (right)
                                [0.60, 0.60, 0.60, 0.60, 0.60, 0.60, 0.60, 0.60, 0.60, 0.60],  # (5th skill) Phantom Intersection (none)
                                [0.60, 0.60, 0.60, 0.60, 0.60, 0.60, 0.60, 0.60, 0.60, 0.60],  # (6th skill) Partial Inclusion (Requirement First)
                                [0.60, 0.60, 0.60, 0.60, 0.60, 0.60, 0.60, 0.60, 0.60, 0.60],  # (7th skill) Partial Inclusion (Provider First)
                                [0.60, 0.60, 0.60, 0.60, 0.60, 0.60, 0.60, 0.60, 0.60, 0.60],  # (8th skill) Partial Inclusion (Full Step, Provider Max Out)
                                [0.60, 0.60, 0.60, 0.60, 0.60, 0.60, 0.60, 0.60, 0.60, 0.60],  # (9th skill) Partial Inclusion (Full Step, Provider Max In)
                                [1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00],  # (10th skill) Partial Inclusion (Crisp Provider Max Out)
                                [0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00]   # (11th job) INCLUSION FOR EVERYTHING        
    ])
   
    job_confidence =    np.array([
                                [0.30, 0.30, 0.30, 0.30, 0.30, 0.30, 0.30, 0.30, 0.30, 0.30],  # (1st skill) Fully Disjoint
                                [0.30, 0.30, 0.30, 0.30, 0.30, 0.30, 0.30, 0.30, 0.30, 0.30],  # (2nd skill) Fully Included
                                [0.30, 0.30, 0.30, 0.30, 0.30, 0.30, 0.30, 0.30, 0.30, 0.30],  # (3rd skill) Phantom Intersection (left)
                                [0.30, 0.30, 0.30, 0.30, 0.30, 0.30, 0.30, 0.30, 0.30, 0.30],  # (4th skill) Phantom Intersection (right)
                                [0.30, 0.30, 0.30, 0.30, 0.30, 0.30, 0.30, 0.30, 0.30, 0.30],  # (5th skill) Phantom Intersection (none)
                                [0.30, 0.30, 0.30, 0.30, 0.30, 0.30, 0.30, 0.30, 0.30, 0.30],  # (6th skill) Partial Inclusion (Requirement First)
                                [0.30, 0.30, 0.30, 0.30, 0.30, 0.30, 0.30, 0.30, 0.30, 0.30],  # (7th skill) Partial Inclusion (Provider First)
                                [0.60, 0.60, 0.60, 0.60, 0.60, 0.60, 0.60, 0.60, 0.60, 0.60],  # (8th skill) Partial Inclusion (Full Step, Provider Max Out)
                                [0.60, 0.60, 0.60, 0.60, 0.60, 0.60, 0.60, 0.60, 0.60, 0.60],  # (9th skill) Partial Inclusion (Full Step, Provider Max In)
                                [0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00],  # (10th skill) Partial Inclusion (Crisp Provider Max Out)
                                [0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00]   # (11th job) INCLUSION FOR EVERYTHING
    ])
   
    learner = np.column_stack((learner_expertise, learner_left, learner_right)) # (S,3)
    jobs = np.stack((job_expertise, job_confidence), axis=2) # (J,S,2)
   
    #### Tests ####
    ANSWER_ADD = np.column_stack(([0.65, 1.4, 0.9, 1.15, 1], [0.2, 0.6, 0.6, 0.85, 0.3], [0.2, 0.2, 0.2, 0.2, 0.1]))
    with TriangleTestManager("ANSWER_ADD", ANSWER_ADD) as ttm:
        ttm.response = triangleAdd(learner[:5], learner[5:])
    
    ANSWER_BROADCAST_MINUS_ADD = np.column_stack(([-0.35, 0.2, -0.15, 0, 0, 0, 0.2, 0.05, 0.15, 0], [0.8, 0.8, 0.8, 1.05, 1, 0.8, 1.2, 1.2, 1.2, 0.7], [1.3, 1.3, 1.3, 1.3, 1.3, 1.3, 1.3, 1.3, 1.3, 1.2]))
    with TriangleTestManager("ANSWER_BROADCAST_MINUS_ADD", ANSWER_BROADCAST_MINUS_ADD) as ttm:
        ttm.response = triangleAdd(learner, np.array([-0.5, 0.7, 1.2]))
    
    ANSWER_SUB = np.column_stack(([-0.35, 0, -0.2, -0.15, 0], [0.2, 0.2, 0.2, 0.45, 0.3], [0.2, 0.6, 0.6, 0.6, 0.1]))
    with TriangleTestManager("ANSWER_SUB", ANSWER_SUB) as ttm:
        ttm.response = triangleSub(learner[:5], learner[5:])
    
    ANSWER_BROADCAST_MINUS_SUB = np.column_stack(([0.65, 1.2, 0.85, 1, 1, 1, 1.2, 1.05, 1.15, 1], [1.3, 1.3, 1.3, 1.55, 1.5, 1.3, 1.7, 1.7, 1.7, 1.2], [0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.7]))
    with TriangleTestManager("ANSWER_BROADCAST_MINUS_ADD", ANSWER_BROADCAST_MINUS_SUB) as ttm:
        ttm.response = triangleSub(learner, np.array([-0.5, 0.7, 1.2]))
    
    ANSWER_MUL = np.column_stack(([0.075, 0.49, 0.1925, 0.325, 0.25], [0.055, 0.37, 0.18, 0.3025, 0.15], [0.075, 0.15, 0.1, 0.125, 0.05]))
    with TriangleTestManager("ANSWER_MUL", ANSWER_MUL) as ttm:
        ttm.response = triangleMul(learner[:5], learner[5:])
    
    ANSWER_BROADCAST_MINUS_MUL = np.column_stack(([-0.075, -0.35, -0.175, -0.25, -0.25, -0.25, -0.35, -0.275, -0.325, -0.25], [0.225, 0.61, 0.365, 0.47, 0.47, 0.47, 0.61, 0.505, 0.575, 0.35], [0.25, 0.91, 0.49, 0.67, 0.67, 0.67, 0.91, 0.73, 0.85, 0.6]))
    with TriangleTestManager("ANSWER_BROADCAST_MINUS_MUL", ANSWER_BROADCAST_MINUS_MUL) as ttm:
        ttm.response = triangleMul(learner, np.array([-0.5, 0.7, 1.2]))
        
    ANSWER_DIV_UNDEF_DISP_HANDLING = np.row_stack(([100/3, 638/7, 0], [np.nan, np.nan, np.nan], [-1,0,1], [1,1,0], [1,1,0], [1/2,0,0], [6,2,2], [1,0.25,0.5]))
    with TriangleTestManager("ANSWER_DIV_UNDEF_DISP_HANDLING", ANSWER_DIV_UNDEF_DISP_HANDLING) as ttm:
        ttm.response = triangleDiv(
            np.row_stack(([1200, 1201, 14], [0,0,0], [1,1,1], [1,1,1], [-1,1,1], [3,0,0], [3,1,1], [3,0,0]), dtype=float), 
            np.row_stack(([36, 57, 92], [0,0,0], [-1,1,1], [1,1,1], [-1,1,1], [6,0,0], [1/2,0,0], [3,1,1]), dtype=float))
    
    TriangleTestManager().printSummary()
