import numpy as np
import warnings
from numba import njit
#from . import helperBenchmark as hb

##### Fuzzy II Arithmetics #####
def scalarToRamp(m:float) -> np.ndarray[float]:
    """Transform any real scalar `m` into a zero-dispersion ramp `<m,m>`

    Args:
        m (float): A real scalar.

    Returns:
        np.ndarray[float]: The ramp representation of the real scalar
    """
    return np.full(2, m)

def scalarToTriangle(m:float, bsp_shape:bool = False) -> np.ndarray[float]:
    """Transform any real scalar `m` into a zero-dispersion triangle `<m,0,0>`

    Args:
        m (float): A real scalar.

    Returns:
        np.ndarray[float]: The triangle representation of the real scalar
    """
    ret = np.array([m,0,0])
    return ret if not bsp_shape else np.expand_dims(np.expand_dims(ret, axis=0), axis=0)

def rampToTriangle(ramp:np.ndarray[float], bsp_shape:bool = False) -> np.ndarray[float]:
    """Transform a ramp `<er, cr>` (batch allowed) into a triangle `<er, er-cr, 0>`.
    Where `er` is the expertise of the ramp and cr the expertise of the left confidence (in absolute term, not in dispersion).

    Args:
        ramp (np.ndarray[float]): `b` ramps packed in the shape `(b,2)`.

    Returns:
        np.ndarray[float]: An array of shape `(b,3)`, triangle representation of the ramp.
    """
    if not bsp_shape:
        Er, Cr = ramp.T
    else:
        Er, Cr = np.einsum("bsp->pbs", ramp)
    
    # We use einsum so that if we have batch (#J) of b triangle, then we can make the end transpose properly
    return np.stack((Er, Er-Cr, np.zeros_like(Er)), axis=-1)

def triangleToRamp(triangle:np.ndarray[float], inverted:bool = False, bsp_shape:bool = False) -> np.ndarray[float]:
    """Function to transform a triangle (or multiple) into a ramp (or inverted ramp if requested). Conceptually you can imagine passing a dispersion to infinity to produce a ramp. 

    Args:
        triangle (np.ndarray[float]): A set of triangle of shape `(#T,3)`
        inverted (bool, optional): If false, transform into left to right ramp, otherwise, right to left ramp. Defaults to False.

    Returns:
        np.ndarray[float]: A set of ramp of shape `(#T,2)`
    """
    # Get the triangle
    ET, CLT, CRT = triangle.T if not bsp_shape else np.einsum("bsp->pbs", triangle)
    
    # Produce the ramp (invert if necessary)
    if not inverted:
        return np.stack((ET, ET-CLT), axis=-1)
    return np.stack((ET, ET+CRT), axis=-1)   
        
def triangleAdd(t1:np.ndarray[float]|float, t2:np.ndarray[float]|float, bsp_shape:tuple[bool,bool] = (False,False)) -> np.ndarray[float]:
    """Add two triangles together (batch allowed).
    Let `t1 = <e1, cl1, cr1>`, `t2 = <e2, cl2, cr2>`. Addition of `t1 + t2` is defined as: `<e1+e2, cl1+cl2, cr1+cr2>`.
    Where `cli` is the dispersion to the left, `cri` to the right and `ei` the main expertise.

    Args:
        t1 (np.ndarray[float]|float): `b` triangles packed in the shape `(b,3)`. If it is a scalar, transform it into triangle with zero dispersion first.
        t2 (np.ndarray[float]|float): `b'` triangles packed in the shape `(b',3)`. Note that b and b' must be broadcastable, scalar transformed into zero dispersion triangle first.

    Returns:
        np.ndarray[float]: An array of shape `(max(b,b'),3)`, containing the addition of the broadcasted triangles
    """
    # Transform input into triangle if necessary
    if isinstance(t1, (float,int)):
        t1 = scalarToTriangle(t1, bsp_shape[0])
    if isinstance(t2, (float,int)):
        t2 = scalarToTriangle(t2, bsp_shape[1])
        
    # Compute result and return
    return t1 + t2

def triangleSub(t1:np.ndarray[float]|float, t2:np.ndarray[float]|float, bsp_shape:tuple[bool,bool] = (False,False)) -> np.ndarray[float]:
    """Subtract two triangles together (batch allowed).
    Let `t1 = <e1, cl1, cr1>`, `t2 = <e2, cl2, cr2>`. Subtraction of `t1 - t2` is defined as: `<e1-e2, cl1+cr2, cr1+cl2>`.
    Where `cli` is the dispersion to the left, `cri` to the right and `ei` the main expertise.

    Args:
        t1 (np.ndarray[float]|float): `b` triangles packed in the shape `(b,3)`. If it is a scalar, transform it into triangle with zero dispersion first.
        t2 (np.ndarray[float]|float): `b'` triangles packed in the shape `(b',3)`. Note that b and b' must be broadcastable, scalar transformed into zero dispersion triangle first.

    Returns:
        np.ndarray[float]: An array of shape `(max(b,b'),3)`, containing the subtraction of the broadcasted triangles
    """
    # Transform input into triangle if necessary
    if isinstance(t1, (float,int)):
        t1 = scalarToTriangle(t1, bsp_shape[0])
    if isinstance(t2, (float,int)):
        t2 = scalarToTriangle(t2, bsp_shape[1])
        
    # Compute results and return
    E1, CL1, CR1 = t1.T if not bsp_shape[0] else np.einsum("bsp->pbs", t1)
    E2, CL2, CR2 = t2.T if not bsp_shape[1] else np.einsum("bsp->pbs", t2)
    
    return np.stack((E1-E2, CL1+CR2, CR1+CL2), axis=-1)

def triangleMul(t1:np.ndarray[float]|float, t2:np.ndarray[float]|float, bsp_shape:tuple[bool,bool] = (False,False)) -> np.ndarray[float]:
    """Multiply two triangles together (batch allowed).
    Let `t1 = <e1, cl1, cr1>`, `t2 = <e2, cl2, cr2>`. Let `v = {(e1-cl1)*(e2-cl2), (e1-cl1)*(e2+cr2), (e1+cr1)*(e2-cl2), (e1+cr1)*(e2+cr2)}`, then the 
    multiplication of `t1 * t2` is defined as: `<e1*e2, e1*e2-min(v), max(v)-e1*e2>`.
    Where `cli` is the dispersion to the left, `cri` to the right and `ei` the main expertise.

    Args:
        t1 (np.ndarray[float]|float): `b` triangles packed in the shape `(b,3)`. If it is a scalar, transform it into triangle with zero dispersion first.
        t2 (np.ndarray[float]|float): `b'` triangles packed in the shape `(b',3)`. Note that b and b' must be broadcastable, scalar transformed into zero dispersion triangle first.

    Returns:
        np.ndarray[float]: An array of shape `(max(b,b'),3)`, containing the multiplication of the broadcasted triangles
    """
    # Transform input into triangle if necessary
    if isinstance(t1, (float,int)):
        t1 = scalarToTriangle(t1, bsp_shape[0])
    if isinstance(t2, (float,int)):
        t2 = scalarToTriangle(t2, bsp_shape[1])
    
    # Get first triangle and compute absolute values
    E1, CL1, CR1 = t1.T if not bsp_shape[0] else np.einsum("bsp->pbs", t1)
    L1, R1 = E1 - CL1, E1 + CR1 
    
    # Get second triangle and compute absolute values
    E2, CL2, CR2 = t2.T if not bsp_shape[1] else np.einsum("bsp->pbs", t2)
    L2, R2 = E2 - CL2, E2 + CR2
    
    # Compute nu
    nu = np.column_stack((L1*L2, L1*R2, R1*L2, R1*R2))
    numin = np.min(nu, axis=1)
    numax = np.max(nu, axis=1)
    
    # Compute E1*E2
    EMUL = E1*E2 
    
    # Make the multiplication
    return np.stack((EMUL, EMUL-numin, numax-EMUL), axis=-1)

def triangleDiv(t1:np.ndarray[float]|float, t2:np.ndarray[float]|float, bsp_shape:tuple[bool,bool] = (False, False)) -> np.ndarray[float]:
    """Divide two triangles together (batch allowed).
    Let `t1 = <e1, cl1, cr1>`, `t2 = <e2, cl2, cr2>`. Let `v = {(e1-cl1)/(e2-cl2), (e1-cl1)/(e2+cr2), (e1+cr1)/(e2-cl2), (e1+cr1)/(e2+cr2)}`, then the 
    division of `t1 / t2` is defined as: `<e1/e2, e1/e2-min(v), max(v)-e1/e2>`.
    Where `cli` is the dispersion to the left, `cri` to the right and `ei` the main expertise.

    Args:
        t1 (np.ndarray[float]|float): `b` triangles packed in the shape `(b,3)`. If it is a scalar, transform it into triangle with zero dispersion first.
        t2 (np.ndarray[float]|float): `b'` triangles packed in the shape `(b',3)`. Note that b and b' must be broadcastable, scalar transformed into zero dispersion triangle first.

    Returns:
        np.ndarray[float]: An array of shape `(max(b,b'),3)`, containing the division of the broadcasted triangles
    ## Warning
        **1. `e2` must be different to zero.**
        **2. If a denominator is zero, fallback to other denominator in `v`**
        **3. If all denominator are zero then `e2` is equal to zero. Don't test your luck, dividing by zero is unmanageable here**
    
    """
    # Transform input into triangle if necessary
    if isinstance(t1, (float,int)):
        t1 = scalarToTriangle(t1, bsp_shape[0])
    if isinstance(t2, (float,int)):
        t2 = scalarToTriangle(t2, bsp_shape[1])
    
    # Get first triangle and compute absolute values
    E1, CL1, CR1 = t1.T if not bsp_shape[0] else np.einsum("bsp->pbs", t1)
    L1, R1 = E1 - CL1, E1 + CR1 
    
    # Get second triangle and compute absolute values
    E2, CL2, CR2 = t2.T if not bsp_shape[1] else np.einsum("bsp->pbs", t2)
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
    return np.stack((EDIV, CLDRet, CRDRet), axis=-1)

def triangleUnion(t1:np.ndarray[float]|float, t2:np.ndarray[float]|float, bsp_shape:tuple[bool,bool] = (False, False)) -> np.ndarray[float]:
    """Make the union of two triangle (batch allowed).
    Let `t1 = <e1, cl1, cr1>`, `t2 = <e2, cl2, cr2>`. Union of `t1 U t2` is defined as: `<max(e1,e2), max(e1,e2)-max(e1-cl1,e2-cl2), max(e1+cr1,e2+cr2)-max(e1,e2)>`.
    Where `cli` is the dispersion to the left, `cri` to the right and `ei` the main expertise.

    Args:
        t1 (np.ndarray[float]|float): `b` triangles packed in the shape `(b,3)`. If it is a scalar, transform it into triangle with zero dispersion first.
        t2 (np.ndarray[float]|float): `b'` triangles packed in the shape `(b',3)`. Note that b and b' must be broadcastable, scalar transformed into zero dispersion triangle first.

    Returns:
        np.ndarray[float]: An array of shape `(max(b,b'),3)`, containing the union of the broadcasted triangles
    """
    # Transform input into triangle if necessary
    if isinstance(t1, (float,int)):
        t1 = scalarToTriangle(t1, bsp_shape[0])
    if isinstance(t2, (float,int)):
        t2 = scalarToTriangle(t2, bsp_shape[1])
    
    # Get first triangle and compute absolute values
    E1, CL1, CR1 = t1.T if not bsp_shape[0] else np.einsum("bsp->pbs", t1)
    L1, R1 = E1 - CL1, E1 + CR1 
        
    # Get second triangle and compute absolute values
    E2, CL2, CR2 = t2.T if not bsp_shape[1] else np.einsum("bsp->pbs", t2)
    L2, R2 = E2 - CL2, E2 + CR2
    
    # Get new expertise and triangle bounds
    ED, LD, RD = np.maximum(E1,E2), np.maximum(L1,L2), np.maximum(R1,R2)
    
    # Compute union and return results
    return np.stack((ED, ED-LD, RD-ED), axis=-1)
    
def triangleDelta(t1:np.ndarray[float]|float, t2:np.ndarray[float]|float, bsp_shape:tuple[bool,bool] = (False,False)) -> np.ndarray[float]:
    """Make the Delta between two triangle (batch allowed).
    Let `t1 = <e1, cl1, cr1>`, `t2 = <e2, cl2, cr2>`. Delta of `Delta(t1,t2)` is defined as: `Union(0, t1-t2)`. (Note that this is actually Lukaciewiecz intersection)
    Where `cli` is the dispersion to the left, `cri` to the right and `ei` the main expertise.

    Args:
        t1 (np.ndarray[float]|float): `b` triangles packed in the shape `(b,3)`. If it is a scalar, transform it into triangle with zero dispersion first.
        t2 (np.ndarray[float]|float): `b'` triangles packed in the shape `(b',3)`. Note that b and b' must be broadcastable, scalar transformed into zero dispersion triangle first.

    Returns:
        np.ndarray[float]: An array of shape `(max(b,b'),3)`, containing the delta of the broadcasted triangles
    """ 
    # Transform input into triangle if necessary
    if isinstance(t1, (float,int)):
        t1 = scalarToTriangle(t1, bsp_shape[0])
    if isinstance(t2, (float,int)):
        t2 = scalarToTriangle(t2, bsp_shape[1])
    
    # Compute the delta as the union between 0 and the subtraction of the triangle t1 and t2
    return triangleUnion(0, triangleSub(t1,t2,bsp_shape),bsp_shape)
    
def rampTriangleDelta(r1:np.ndarray[float]|float, t2:np.ndarray[float]|float, bsp_shape:tuple[bool,bool] = (False,False)) -> np.ndarray[float]:
    """Make the Delta between a ramp (first) and a triangle (batch allowed).
    Let `r1 = <er, cr>`, `t2 = <e2, cl2, cr2>`. Delta of `Delta(r1,t2)` is defined as: `Union(0, t1-t2)`. (Note that this is actually Lukaciewiecz intersection)
    Where `cl2` is the dispersion to the left of the triangle, `cri` to the right and `ei` the main expertise.
    Additionally, `er` is the main expertise of the ramp, `cr` the accepted expertise and `t1` the triangular representation of `r1`.

    Args:
        r1 (np.ndarray[float]|float): `b` ramps packed in the shape `(b,2)`. If it is a scalar, transform it into ramps with zero dispersion first.
        t2 (np.ndarray[float]|float): `b'` triangles packed in the shape `(b',3)`. Note that b and b' must be broadcastable, scalar transformed into zero dispersion triangle first.

    Returns:
        np.ndarray[float]: An array of shape `(max(b,b'),3)`, containing the delta of the broadcasted ramps and triangles
    """ 
    # Transform input into triangle if necessary
    if isinstance(r1, (float,int)):
        r1 = scalarToRamp(r1)
    if isinstance(t2, (float,int)):
        t2 = scalarToTriangle(t2)
    
    # Transform the ramp into triangle, then compute the delta
    t1 = rampToTriangle(r1, bsp_shape[0])
    return triangleDelta(t1, t2, bsp_shape)

def mirror01Triangle(triangle:np.ndarray[float], bsp_shape:bool = False) -> np.ndarray[float]:
    """Take triangles between 0 and 1 and mirror them wrt the segment (i.e. 0 becomes 1, 1 becomes 0, e becomes 1-e, clt -> crt, crt-clt). 

    Args:
        triangle (np.ndarray[float]): An array of triangle of shape `(#T, 3)`

    Returns:
        np.ndarray[float]: An array of mirror triangle of shape `(#T, 3)`
    """
    # Get the triangles
    if not bsp_shape:
        ET, CLT, CRT = triangle.T
    else:
        ET, CLT, CRT = np.einsum("bsp->pbs", triangle)
    
    
    # Check that the the mirror is happening on the right segment, otherwise the mirror is different
    assert 0 <= np.max(ET) <= 1
    assert 0 <= np.min(ET) <= 1
    assert np.all(ET-CLT >= 0)
    assert np.all(ET+CRT <= 1)
    
    # Perform mirroring on 0-1 subset 
    return np.stack((1-ET, CRT, CLT), axis=-1)

def mirror01Ramp(ramp:np.ndarray[float]) -> np.ndarray[float]:
    """Take ramps between 0 and 1 and mirror them wrt the segment (i.e. 0 becomes 1, 1 becomes 0, e becomes 1-e, cr becomes 1-cr).

    Args:
        ramp (np.ndarray[float]): An array of ramp of shape `(#R, 2)`.

    Returns:
        np.ndarray[float]: An array of mirrored ramps of shape `(#R, 2)`
    """
    # Check that the segment is the right one
    assert np.all(0 <= ramp)
    assert np.all(ramp <= 1)
     
    # Return mirrored ramp
    return 1 - ramp

# VERIFIED
def inclusionDegree(learner: np.ndarray[float], jobs: np.ndarray[float]) -> np.ndarray[float]:
    """Compute inclusion degree between a learner with respect to a set of jobs, or multiple learner with respect to a job. The size must be broadcastable.

    Args:
        learner (np.ndarray[float]): An array of learner of size `(#L, #S, 3)`, with `#L` number of learner, `#S` number of skills (This is a triangle)
        jobs (np.ndarray[float]): An array of jobs of size `(#J, #S, 2)`, with `#J` number of jobs, `#S` number of skills. (This is a ramp)

    Returns:
        np.ndarray[float]: An array of shape `(max(#J, #L), #S)` representing the inclusion degree of the learner within the set of jobs?
    """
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
    out = np.zeros((max(ep.shape[0], er.shape[0]), er.shape[1]), dtype=float)
    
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
        ## Compute provider OUT, provider equal without right dispersion and provider IN subcase masks
        outProviderMask = fullStepMask & (ep <= er)
        equalProviderDegenerateRightMask = fullStepMask & (ep==er) & (crp==0)
        inProviderMask = fullStepMask & (ep > er)

        # Initialise the results
        integral = np.zeros_like(out)

        # OUT case, Equal without right dispersion, then IN case
        with np.errstate(divide="ignore", invalid="ignore"):
            integral[outProviderMask] = ((right - ix2) * P2(ix2) / 2)[outProviderMask]
            integral[equalProviderDegenerateRightMask] = 0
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

# VERIFIED
def minimumInclusionDegree(learner:np.ndarray[float], jobs:np.ndarray[float], inverted:bool = False, bsp_shape:bool = False) -> np.ndarray[float]:
    """Compute the minimum inclusion degree for a learner wrt a set of jobs and each skill.

    Args:
        learner (np.ndarray[float]): A learner of shape `(1,#S,3)`
        jobs (np.ndarray[float]): A set of jobs of shape `(#J,#S,2)`
        inverted (bool, optional): If False, expect left to right ramps, otherwise, right to left. Defaults to False.

    Returns:
        np.ndarray[float]: An array of shape (#J) giving the minimum inclusion degree for each job.
    """
    if not inverted:
        return inclusionDegree(learner, jobs).min(axis=1)
    return invertedInclusionDegree(learner, jobs, bsp_shape).min(axis=1)

# VERIFIED (Work because the mirrors transfers the problems into simple InclusionDegree and ensure equivalent results.)
def invertedInclusionDegree(learner: np.ndarray[float], providers: np.ndarray[float], bsp_shape:bool = False) -> np.ndarray[float]:
    """Inclusion degree with mirrored triangle and mirrored ramps. (Provider)

    Args:
        learner (np.ndarray[float]): A learner of shape `(1, #S, 3)`
        providers (np.ndarray[float]): A set of course acquirement of shape `(#L, #S, 2)` as inverted ramps

    Returns:
        np.ndarray[float]: Inclusion degree of learner with provider.
    """
    return inclusionDegree(mirror01Triangle(learner, bsp_shape), mirror01Ramp(providers))

# VERIFIED
def triangleCentroidDefuzzification(triangle:np.ndarray[float], bsp_shape:bool = False) -> np.ndarray[float]:
    """Take triangle as input and return the centroid defuzzification

    Args:
        triangle (np.ndarray[float]): A set of triangle of shape `(#T,3)`

    Returns:
        np.ndarray[float]: The centroid of those triangle `(#T,1)`
    """
    # Get the triangle
    ET, CLT, CRT = triangle.T if not bsp_shape else np.einsum("bsp->pbs", triangle)
    
    # Return the centroid from the absolute positions
    return (3*ET - CLT + CRT)/3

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
def _nb_inclusionDegree(learner:np.ndarray[float], jobs:np.ndarray[float]) -> np.ndarray[float]:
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
                    # Equality + no right provider dispersion case
                    if crp == 0 and ep == er:
                        out[n, s] = 0
                        continue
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
def _nb_invertedInclusionDegree(learner:np.ndarray[float], jobs:np.ndarray[float]) -> np.ndarray[float]:
    invertedLearner = np.empty_like(learner)
    invertedLearner[:,:,0] = 1 - learner[:,:,0]
    invertedLearner[:,:,1] = learner[:,:,2]
    invertedLearner[:,:,2] = learner[:,:,1]
    return _nb_inclusionDegree(invertedLearner, 1-jobs)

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
    
    ANSWER_CRITIC_MUL = np.array([[-1,3,3]])
    with TriangleTestManager("ANSWER_CRITIC_MUL", ANSWER_CRITIC_MUL) as ttm:
        ttm.response = triangleMul(np.array([-1,1,1]), np.array([1,2,1]))
    
    ANSWER_DIV_UNDEF_DISP_HANDLING = np.row_stack(([100/3, 638/7, 0], [np.nan, np.nan, np.nan], [-1,0,1], [1,1,0], [1,1,0], [1/2,0,0], [6,2,2], [1,0.25,0.5]))
    with TriangleTestManager("ANSWER_DIV_UNDEF_DISP_HANDLING", ANSWER_DIV_UNDEF_DISP_HANDLING) as ttm:
        ttm.response = triangleDiv(
            np.row_stack(([1200, 1201, 14], [0,0,0], [1,1,1], [1,1,1], [-1,1,1], [3,0,0], [3,1,1], [3,0,0]), dtype=float), 
            np.row_stack(([36, 57, 92], [0,0,0], [-1,1,1], [1,1,1], [-1,1,1], [6,0,0], [1/2,0,0], [3,1,1]), dtype=float))
    
    ANSWER_TRIANGLE_UNION = np.array([[0,0,3]])
    with TriangleTestManager("ANSWER_TRIANGLE_UNION", ANSWER_TRIANGLE_UNION) as ttm:
        ttm.response = triangleUnion(np.array([-1,1,4]), np.array([0,0,1]))
    
    TriangleTestManager().printSummary()
