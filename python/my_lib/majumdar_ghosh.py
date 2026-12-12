"""
Majumdar-Ghosh (MG) module
This module defines methods and variables for the MG model.
Apart from packages available via pip, it also requires `qutip_tools` from jtools.

Abbreviations:
MG - Majumdar-Ghosh
PBC - periodic boundary conditions
OBC - open boundary conditions
MPS - matrix product state
NN - nearest neighbours
Contact: Josias Langbehn JLangbehn@zedat.fu-berlin.de
"""

import logging

logger = logging.getLogger(__name__)

import gc

import jtools.qutip_tools as qtools
import qutip as qt
import numpy as np
from sympy.physics.quantum.cg import CG as clebsch_gordan
import itertools
import scipy


def sxs05_to_computational(sx, j, mj, reverse=False):
    """
    Helper function. Calculate the state |j,mj> from coupling 3 spin 1/2 particles where two spin 1/2 are coupled into
    a spin sx state before coupling to the third s=1/2. Note that the order matters: coupling spins (i1, i2) into sx
    and the coupling to i3 gives different state than coupling (i2,i3) into sx and then coupling to i1. These two states
    are discriminated by the `reverse` kwarg.
    :param sx: spin 1
    :type sx: float
    :param j: total spin of output state
    :type j: float
    :param mj: spin z-projection of output state
    :type mj: float
    :param reverse: Wether to couple (i1, i2) to i3 or (i2,i3) to i1
    :type reverse: bool
    :return: 3 particle spin state
    :rtype: qt.Qobj
    """
    s1 = sx
    s2 = 1 / 2
    out = qt.zero_ket(8)
    out.dims = [[2, 2, 2], [1, 1, 1]]

    for ms1 in np.arange(0, 2 * s1 + 1) - s1:
        for ms2 in np.arange(0, 2 * s2 + 1) - s2:
            i2 = qtools.spin_to_index(ms2, S=s2)
            cg = float(qtools.clebsch_gordan(s1, ms1, s2, ms2, j, mj).doit())
            states = [qtools.s2_state(s1, ms1, s1=1 / 2, s2=1 / 2), qt.basis(2, i2)]
            if reverse:
                states = states[::-1]
            out += cg * qt.tensor(states)

    return out


def proj_j_clebsch_gordan(n, j, i1, i2, i3, verbose=False):
    """
    Projector onto spin total J space from three spin=1/2 particles at sites i1,i2,i3.
    Similar to `proj_j_clebsch_gordan` in AKLT.py.
    :param n: chain length
    :type n: int
    :param j: total spin
    :type j: float
    :param i1: first site
    :type i1: int
    :param i2: second site
    :type i2: int
    :param i3: third site
    :type i3: int
    :param verbose: Print verbose
    :type verbose: bool
    :return: Projector
    :rtype: qt.Qobj
    """
    if i1 == i2 or i1 == i3 or i2 == i3:
        raise ValueError
    i1, i2, i3 = i1 % n, i2 % n, i3 % n
    i1, i2, i3 = sorted([i1, i2, i3])
    if verbose:
        logger.debug('i1: %s \t i2: %s \t i3: %s', i1, i2, i3)
    s = 1 / 2
    dim_s = int(2 * s + 1)

    qobj_list = []
    if i1 > 0:
        qobj_list += [qt.qeye(dim_s)] * i1
    qobj_list.append(None)
    if abs(i1 - i2) > 1:
        qobj_list += [qt.qeye(dim_s)] * (abs(i1 - i2) - 1)
    qobj_list.append(None)
    if abs(i3 - i2) > 1:
        qobj_list += [qt.qeye(dim_s)] * (abs(i3 - i2) - 1)
    qobj_list.append(None)
    if i3 < n - 1:
        qobj_list += [qt.qeye(dim_s)] * (n - i3 - 1)

    out = 0
    for s12, mj in list(itertools.product([1, 0], np.arange(-j, j + 1))):
        for l12, r12 in itertools.product(range(-s12, s12 + 1), repeat=2):
            for l1, l2, l3, r1, r2, r3 in itertools.product([-1 / 2, 1 / 2], repeat=6):
                cg_l123 = float(clebsch_gordan(s12, l12, 1 / 2, l3, j, mj).doit())
                cg_r123 = float(clebsch_gordan(s12, r12, 1 / 2, r3, j, mj).doit())
                cg_l12 = float(clebsch_gordan(1 / 2, l1, 1 / 2, l2, s12, l12).doit())
                cg_r12 = float(clebsch_gordan(1 / 2, r1, 1 / 2, r2, s12, r12).doit())

                if any(np.array([cg_l123, cg_r123, cg_l12, cg_r12]) == 0):
                    continue

                ket_1 = qt.basis(2, qtools.spin_to_index(l1, S=1 / 2))
                ket_2 = qt.basis(2, qtools.spin_to_index(l2, S=1 / 2))
                ket_3 = qt.basis(2, qtools.spin_to_index(l3, S=1 / 2))

                bra_1 = qt.basis(2, qtools.spin_to_index(r1, S=1 / 2)).dag()
                bra_2 = qt.basis(2, qtools.spin_to_index(r2, S=1 / 2)).dag()
                bra_3 = qt.basis(2, qtools.spin_to_index(r3, S=1 / 2)).dag()
                qobj_list[i1] = ket_1 * bra_1
                qobj_list[i2] = ket_2 * bra_2
                qobj_list[i3] = ket_3 * bra_3

                out += cg_l123 * cg_r123 * cg_l12 * cg_r12 * qt.tensor(qobj_list)
    return out


def mg_ground_state(n, orth=False):
    """
    Create the two MG ground states. They are given by a product of singlet states on "odd" resp. "even"
    links (c.f. https://en.wikipedia.org/wiki/Majumdar%E2%80%93Ghosh_model). Note that this formulation does
    not yield two orthonormal states. For orthonormality set orth=True.
    :param n: chain length
    :type n: int
    :param orth: if true, orthonormalize the second w.r.t the first state
    :type orth: bool
    :return: list of two ground states
    :rtype: list
    """
    v1 = qt.tensor(n // 2 * [qtools.s2_state(0, 0, s1=1 / 2, s2=1 / 2)])
    v1 /= v1.norm()
    v2 = np.array(v1).reshape(n * [2])
    v2 = v2.transpose(np.roll(range(n), -1)).reshape((2 ** n, 1))
    v2 = qt.Qobj(v2, dims=v1.dims)
    v2 /= v2.norm()
    if orth:
        w1, w2 = scipy.linalg.orth(np.array([v1, v2])[:, :, 0].T).T
        w1, w2 = qt.Qobj(w1, dims=v1.dims), qt.Qobj(w2, dims=v2.dims)
        return w1, w2
    return v1, v2


def h_mg_tot(n, clebsch_gordan=False):
    """
    Build the MG hamiltonian on a chain of n sites
    :param n: chain length
    :type n: int
    :param clebsch_gordan: if true, use Clebsch-Gordan coefficients. May be faster for long chains.
    :type clebsch_gordan: bool
    :return: MG Hamiltonian
    :rtype: qt.Qobj
    """
    out = 0

    if clebsch_gordan:
        for i in range(n):
            out += 15 * proj_j_clebsch_gordan(n=n, j=3 / 2, i1=i, i2=i + 1, i3=i + 2)
            out += 3 * proj_j_clebsch_gordan(n=n, j=1 / 2, i1=i, i2=i + 1, i3=i + 2)
        out -= 3 * n * qt.qeye([2] * n)
    else:
        h_mg_glob = qt.tensor(h_mg, *[qt.identity(2) for _ in range(n - 3)])
        for i in range(n):
            # print(f"{i + 1} / {n}", end="\n")
            gc.collect()
            out += qtools.rotate_operator(h_mg_glob, i, qutip=True)
        # print("")
    return out

def jump_op_dilute(n, c_ops=None, γ=1, dtype="csr"):
    """
    Globalize jump operators acting only on the first link (1,2).
    :param n: chain length
    :type n: int
    :param c_ops: list of jump operators. If none, use u_list.
    :type c_ops:  list
    :return: list of globalized jump operators
    :rtype: list
    """
    if c_ops is None:
        c_ops = u_list
    return [np.sqrt(γ) * qtools.globalize_operator(u, n=n).to(dtype) for u in c_ops]


# Build MG Hamiltonian using projectors
h_mg = 0
for mj in [-1 / 2, 1 / 2]:
    vec = sxs05_to_computational(1, 1 / 2, mj)
    h_mg += 3 * vec * vec.dag()

for mj in [-1 / 2, 1 / 2]:
    vec = sxs05_to_computational(0, 1 / 2, mj)
    h_mg += 3 * vec * vec.dag()

for mj in [-3 / 2, -1 / 2, 1 / 2, 3 / 2]:
    vec = sxs05_to_computational(1, 3 / 2, mj)
    h_mg += 15 * vec * vec.dag()

h_mg -= 3 * qt.qeye([2, 2, 2])

# Define three jump operators targeting on of the two single product states
u1 = (
    qtools.s2_state(0, 0, s1=1 / 2, s2=1 / 2)
    * qtools.s2_state(1, 1, s1=1 / 2, s2=1 / 2).dag()
)
u2 = (
    qtools.s2_state(0, 0, s1=1 / 2, s2=1 / 2)
    * qtools.s2_state(1, 0, s1=1 / 2, s2=1 / 2).dag()
)
u3 = (
    qtools.s2_state(0, 0, s1=1 / 2, s2=1 / 2)
    * qtools.s2_state(1, -1, s1=1 / 2, s2=1 / 2).dag()
)

u_list = [u1, u2, u3]

# Basis of total spin J=0,1 for two sites
s0_basis = [qtools.s2_state(0, 0, s1=1 / 2, s2=1 / 2)]
s1_basis = [qtools.s2_state(1, mj, s1=1 / 2, s2=1 / 2) for mj in range(-1, 1 + 1)]
s01_basis = s1_basis + s0_basis
s01_basis_np = qtools.qt_to_np(s01_basis)[:,:,0].T
s01_basis_qt = qt.Qobj(s01_basis_np, dims=[[2, 2], [2, 2]])

# Basis of total spin J=1/2 for three sites
s05_basis = [
    sxs05_to_computational(1, 1 / 2, 1 / 2),
    sxs05_to_computational(1, 1 / 2, -1 / 2),
    sxs05_to_computational(0, 1 / 2, 1 / 2),
    sxs05_to_computational(0, 1 / 2, -1 / 2),
]

# Basis of total spin J=1/2 for three sites. Different from above by order in which the spins are coupled
s05_basis_rev = [
    sxs05_to_computational(1, 1 / 2, 1 / 2, reverse=True),
    sxs05_to_computational(1, 1 / 2, -1 / 2, reverse=True),
    sxs05_to_computational(0, 1 / 2, 1 / 2, reverse=True),
    sxs05_to_computational(0, 1 / 2, -1 / 2, reverse=True),
]

# Basis of total spin J=3/2 for three sites
s15_basis = [
    sxs05_to_computational(1, 3 / 2, -3 / 2),
    sxs05_to_computational(1, 3 / 2, -1 / 2),
    sxs05_to_computational(1, 3 / 2, 1 / 2),
    sxs05_to_computational(1, 3 / 2, 3 / 2),
]

# Basis of total spin J=3/2 for three sites. Different from above by order in which the spins are coupled
s15_basis_rev = [
    sxs05_to_computational(1, 3 / 2, -3 / 2, reverse=True),
    sxs05_to_computational(1, 3 / 2, -1 / 2, reverse=True),
    sxs05_to_computational(1, 3 / 2, 1 / 2, reverse=True),
    sxs05_to_computational(1, 3 / 2, 3 / 2, reverse=True),
]

# Define bases for J=1/2,3/2
s0515_basis = s05_basis + s15_basis
# Define bases for J=1/2,3/2 reversed coupling order
s0515_basis_rev = s05_basis_rev + s15_basis_rev

s0515_basis_np = qtools.qt_to_np(s0515_basis)[:,:,0].T
s0515_basis_qt = qt.Qobj(s0515_basis_np, dims=[[2, 2, 2], [2, 2, 2]])

s0515_basis_rev_np = qtools.qt_to_np(s0515_basis_rev)[:, :, 0].T
s0515_basis_rev_qt = qt.Qobj(s0515_basis_rev_np, dims=[[2, 2, 2], [2, 2, 2]])

# Define jump operators going from J=3/2 to J=1/2
u_list_15 = [x * y.dag() for x, y in zip(s05_basis, s15_basis)]
u_list_15_rev = [x * y.dag() for x, y in zip(s05_basis_rev, s15_basis_rev)]

v1_basis = s0515_basis[2:4]
v2_basis = s0515_basis_rev[2:4]
v12_basis = v1_basis + v2_basis

# Define projectors onto various spin subspaces
proj_s0 = sum(x.proj() for x in s0_basis)
proj_s1 = sum(x.proj() for x in s1_basis)
proj_s05 = sum(x.proj() for x in s05_basis)
proj_s15 = sum(x.proj() for x in s15_basis)

a0 = np.array([[0,1,0], [0,0,0], [1/np.sqrt(2),0,0]])
a1 = np.array([[0,0,1], [-1/np.sqrt(2),0,0], [0,0,0]])
a_list = np.array([a0,a1])
