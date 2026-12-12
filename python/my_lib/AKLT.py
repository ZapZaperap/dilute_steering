"""
AKLT module
This module defines methods and variables for the AKLT model.
Apart from packages available via pip, it also requires `qutip_tools` from jtools.

Abbreviations:
PBC - periodic boundary conditions
OBC - open boundary conditions
MPS - matrix product state
NN - nearest neighbours
Contact: Josias Langbehn JLangbehn@zedat.fu-berlin.de
"""

import logging

logger = logging.getLogger(__name__)

import jtools.qutip_tools as qtools
import numpy as np
import qutip as qt
import itertools
import math
from sympy.physics.quantum.cg import CG as clebsch_gordan


def mps_aklt(n):
    """
    Build the unique AKLT ground state (PBC) from its MPS formulation.
    :param n: chain length
    :type n: int
    :return: AKLT ground state
    :rtype: qt.Qobj
    """
    return qtools.trans_mps(n, a_list)


def h_aklt(n, proj=True, verbose=False, clebsch_gordan=False, pbc=True):
    """
    Build the AKLT Hamiltonian on a chain of n sites.
    :param n: chain length
    :type n: int
    :param proj: Only relevant if clebsch_gordan==False.
    If proj==True, build Hamiltonian from projectos on J=2 subspace.
    Else use the original AKLT formulation using spin operators
    :type proj: bool
    :param verbose: Print progress
    :type verbose: bool
    :param clebsch_gordan: Build Hamiltonian using Clebsch-Gordan coefficients. May be faster for large chains
    :type clebsch_gordan: bool
    :param pbc: returns Hamiltonian with periodic boundary conditions if True. Open boundary conditions otherwise
    :type pbc: bool
    :return: AKLT Hamiltonian
    :rtype: qt.Qobj
    """
    h_aklt = 0
    if clebsch_gordan:
        for i in range(n):
            if not pbc and i==n-1:
                break
            if verbose:
                logger.debug('%s / %s', i + 1, n)
            h_aklt += proj_j_clebsch_gordan(n=n, j=2, i1=i, i2=i + 1)
        return h_aklt

    if proj:
        h12_qt = qt.tensor(proj_s2, *[qt.identity(3) for _ in range(n - 2)])
    else:
        h12_qt = qt.tensor(h_spin_aklt, *[qt.identity(3) for _ in range(n - 2)])

    for i in range(n):
        if not pbc and i == n - 1:
            break
        if verbose:
            logger.debug('%s / %s', i + 1, n)
        h_aklt += qtools.rotate_operator(h12_qt, i, qutip=True)
    return h_aklt


def proj_s2_global(n):
    """
    Create the projector onto J=2 on link (1,2) of a chain of n sites
    :param n: chain length
    :type n: int
    :return: Projector onto J=2
    :rtype: qt.Qobj
    """
    return qt.tensor(proj_s2, *[qt.identity(3)] * (n - 2))


def proj_j_clebsch_gordan(n, j, i1, i2, s=1):
    """
    Build the projector onto total spin J=j on a chain of n sites by coupling local spins at sites i1 and i2.
    This method uses Clebsch-Gordan coefficients.
    :param n: chain length
    :type n: int
    :param j: total spin that we project on to
    :type j: float
    :param i1: site 1
    :type i1: int
    :param i2: site 2
    :type i2: int
    :param s: local spins
    :type s: float
    :return: Projector onto j
    :rtype: qt.Qobj
    """
    if i1 == i2:
        # can not couple spin with itself
        raise ValueError
    i1, i2 = i1 % n, i2 % n  # wrap sites around the chain, i.e. n+1 -> 0
    if i1 > i2:
        i1, i2 = i2, i1  # canonical ordering: i1 < i2

    dim_s = int(2 * s + 1)  # dimension of local spin space
    ms_range = list(range(-s, s + 1))  # range of z-projection values ms

    qobj_list = []
    if min(i1, i2) > 0:
        # Neither i1 nor i2 are at the beginning of the chain
        qobj_list += [qt.qeye(dim_s)] * min(i1, i2)
    qobj_list.append(None)  # placeholder for i1
    if abs(i1 - i2) > 1:
        # i1, i2 are not NN
        qobj_list += [qt.qeye(dim_s)] * (abs(i1 - i2) - 1)
    qobj_list.append(None)  # placeholder for i2
    if max(i1, i2) < n - 1:
        # Neither i1 nor i2 are at the end of the chain
        qobj_list += [qt.qeye(dim_s)] * (n - max(i1, i2) - 1)

    out = 0
    for mj in range(-j, j + 1):
        for m1, n1, m2, n2 in itertools.product(ms_range, repeat=4):
            cg1 = float(clebsch_gordan(s, m1, s, m2, j, mj).doit())
            cg2 = float(clebsch_gordan(s, n1, s, n2, j, mj).doit())
            if cg1 == 0 or cg2 == 0:
                continue
            ket_1 = qt.basis(dim_s, qtools.spin_to_index(m1, S=s))
            bra_1 = qt.basis(dim_s, qtools.spin_to_index(n1, S=s)).dag()
            ket_2 = qt.basis(dim_s, qtools.spin_to_index(m2, S=s))
            bra_2 = qt.basis(dim_s, qtools.spin_to_index(n2, S=s)).dag()

            qobj_list[i1] = ket_1 * bra_1
            qobj_list[i2] = ket_2 * bra_2
            out += cg1 * cg2 * qt.tensor(qobj_list)

    return out


def jump_op_dilute(n, c_ops=None, γ=1, dtype="csr"):
    """
    Globalize jump operators acting only on the first link (1,2)!
    :param n: chain length
    :type n: int
    :param c_ops: List of jump operators. If none, use the 5 jump operators from https://link.aps.org/doi/10.1103/PhysRevResearch.2.033347
    :type c_ops: list
    :return: list of globalized jump operators
    :rtype: list
    """
    if c_ops is None:
        c_ops = u_list
    return [np.sqrt(γ) * qt.tensor(u, *[qt.identity(3) for _ in range(n - 2)]).to(dtype) for u in c_ops]


def jump_op_dense(n, c_ops=None, flat=True, pbc=True):
    """
    Globalize jump operators acting on all links (i,i+1)
    :param n: chain length
    :type n: int
    :param c_ops: list of jump operators. If none, use the 5 jump operators from https://link.aps.org/doi/10.1103/PhysRevResearch.2.033347
    :type c_ops: list
    :param flat: Return a 1D list, otherwise return a (m,n) dimensional lis where m is the number of jump operators
    :type flat: bool
    :return: (nested) list of jump operators
    :rtype: list
    """
    jump_list = jump_op_dilute(n, c_ops=c_ops)
    out = []
    nmax = n
    if not pbc:
        nmax = n-1

    for op in jump_list:
        if flat:
            out += [qtools.rotate_operator(op, i, qutip=True) for i in range(nmax)]
        else:
            out.append([qtools.rotate_operator(op, i, qutip=True) for i in range(nmax)])
    return out

def h_blbq(n, x, x_angle=True, pbc=True):
    """
    Hamiltonian of the bilinear, biquadradic (BLBQ) isotropic spin-1 chain. AKLT special case for beta=-1/3
    :param n: chain size
    :type n: int
    :param x: scaling parameter
    :type x: float
    :param x_angle: maps scaling parameter onto circle if True
    :type x_angle: bool
    :return: BLBQ hamiltonian
    :rtype: qt.Qobj
    """
    ss = qtools.globalize_and_rotate_op(s_dot_s, n)
    ss2 = qtools.globalize_and_rotate_op(s_dot_s_squared, n)
    if not pbc:
        ss = ss[:-1]
        ss2 = ss2[:-1]

    out = 0

    a, b = 1, x
    if x_angle:
        a, b = np.cos(x), np.sin(x)
    for n, (op1, op2) in enumerate(zip(ss, ss2)):
        out += a * op1 - b * op2

    return out


"""
Define objects
"""

s_dot_s = sum(qt.tensor(x, x) for x in [qt.spin_Jx(1), qt.spin_Jy(1), qt.spin_Jz(1)])
s_dot_s_squared = s_dot_s * s_dot_s


j_vec_0 = [
    qt.tensor(x, qt.identity(3)) for x in qt.spin_J_set(1)
]  # Spin operators Sx, Sz, Sz acting on the first of two sites
j_vec_1 = [
    qt.tensor(qt.identity(3), x) for x in qt.spin_J_set(1)
]  # Spin operators Sx, Sz, Sz acting on the second of two sites

# Build the AKLT Hamiltonian using spin operators, c.f. https://en.wikipedia.org/wiki/AKLT_model
h_spin_aklt = sum(
    x * y for x, y in zip(j_vec_0, j_vec_1)
)  # Scalar product $\vec{S}_1 \cdot \vec{S}_2$
h_spin_aklt += (
    1 / 3 * h_spin_aklt * h_spin_aklt
)  # Add the quartic term to the Hamiltonian

# Build the projector onto J=2
proj_s2 = 0
for mj in [-2, -1, 0, 1, 2]:
    proj_s2 += qtools.s2_state(2, mj) * qtools.s2_state(2, mj).dag()

# Build the projector onto J=1
proj_s1 = 0
for mj in [-1, 0, 1]:
    proj_s1 += qtools.s2_state(1, mj) * qtools.s2_state(1, mj).dag()

# Build the projector onto J=0
proj_s0 = qtools.s2_state(0, 0) * qtools.s2_state(0, 0).dag()

# Build the projector onto J=0,1
proj_s01 = proj_s0 + proj_s1

# Define the 5 jump operators from https://link.aps.org/doi/10.1103/PhysRevResearch.2.033347
u1 = qtools.s2_state(1, 1) * qtools.s2_state(2, 2).dag()
u2 = qtools.s2_state(1, 1) * qtools.s2_state(2, 1).dag()
u3 = qtools.s2_state(1, 0) * qtools.s2_state(2, 0).dag()
u4 = qtools.s2_state(1, -1) * qtools.s2_state(2, -1).dag()
u5 = qtools.s2_state(1, -1) * qtools.s2_state(2, -2).dag()
u_list = [u1, u2, u3, u4, u5]

# Define basis spanning J=0, J=1, J=2 subspaces
s0_basis = [qtools.s2_state(0, mj) for mj in range(0, 0 + 1)]
s1_basis = [qtools.s2_state(1, mj) for mj in range(-1, 1 + 1)]
s2_basis = [qtools.s2_state(2, mj) for mj in range(-2, 2 + 1)]
s01_basis = s0_basis + s1_basis
s012_basis = s2_basis + s1_basis + s0_basis
s012_basis_np = np.array([x.full() for x in s012_basis])[:, :, 0].T
s012_basis_qt = qt.Qobj(s012_basis_np, dims=[[3, 3], [3, 3]])

# Define "raising operator" S+: raises mj only in the J=2 subspace
s2_plus = sum(
    [
        qtools.s2_state(2, mj + 1) * qtools.s2_state(2, mj).dag()
        for mj in range(-2, 2 + 1)
    ]
)
s2_minus = s2_plus.dag()

# Define "Sx" on J=2 subspace. Note that this is not equivalent to Sx on a 5 dimensional Hilbertspace.
# For the "correct" Sx look at `j2_x`. Only maintained for backward compatibility.
s2_x = s2_plus + s2_minus

# Define "S2 coupler": couples any state on the J=2 subspace with |2,2>.
s2_coupler = sum(
    [qtools.s2_state(2, 2) * qtools.s2_state(2, mj).dag() for mj in range(-2, 2)]
)
s2_coupler += s2_coupler.dag()

# Define Sx operator on the 5 dimensional J=2 subspace.
j2_x = 0 * np.identity(9, dtype=complex)
j2_x[:5, :5] = qt.spin_Jx(2).full()
j2_x = qt.Qobj(j2_x)
j2_x.dims = [[3, 3], [3, 3]]
j2_x = s012_basis_qt * j2_x * s012_basis_qt.dag()

# Define all 25 operators spanning the operator space on J=2
s2_su5 = 25 * [0 * np.identity(9, dtype=complex)]
for i, x in enumerate(qtools.generate_gell_mann(5, identity=True, qutip=False, dense=True)):
    s2_su5[i][:5, :5] = x#.todense()
    s2_su5[i] = (
        s012_basis_qt * qt.Qobj(s2_su5[i], dims=proj_s2.dims) * s012_basis_qt.dag()
    )

aP = np.sqrt(2 / 3) * qt.sigmap()
a0 = -np.sqrt(1 / 3) * qt.sigmaz()
aM = -np.sqrt(2 / 3) * qt.sigmam()
a_list = np.array([aM.full(), a0.full(), aP.full()])