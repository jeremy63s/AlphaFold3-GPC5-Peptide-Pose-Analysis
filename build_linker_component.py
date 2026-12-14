"""Build the C-terminal azido-lysine / DBCO-triazole / PEG12 linker CCD component.

The peptides carry a C-terminal lysine whose side-chain azide was reacted with a
DBCO reagent (strain-promoted azide-alkyne cycloaddition), tethering the peptide
to a PEG2000 liposome linker. Only a 12-unit PEG stub is modelled.

Writes a single CCD component 'LPG' with ideal coordinates.

Run inside the AlphaFold 3 container image:
    python build_linker_component.py <output.cif>
"""
import json
import sys

import numpy as np
from alphafold3.cpp import cif_dict
from alphafold3.data.tools import rdkit_utils
from rdkit import Chem
from rdkit.Chem import AllChem as rd_all_chem
from rdkit.Chem import Descriptors, rdMolDescriptors

CODE = 'LPG'
PEG_UNITS = 12

# Lysine (free acid, L) -> side chain CE -> triazole N1 -> DBCO dibenzoazocine
# -> azocine N acylated -> propanamide spacer -> (OCH2CH2)x12 -> OCH3 cap.
TAIL = 'C(=O)CC' + 'OCC' * PEG_UNITS + 'OC'
SMILES = f'O=C(O)[C@@H](N)CCCCn1nnc2-c3ccccc3CN({TAIL})c3ccccc3-c21'


def main():
    mol = Chem.MolFromSmiles(SMILES)
    assert mol is not None, 'SMILES failed to parse'
    Chem.SanitizeMol(mol)
    assert Chem.GetFormalCharge(mol) == 0
    assert len(Chem.GetMolFrags(mol)) == 1

    # Topology must be the fused DBCO system, not an accidental isomer.
    rings = sorted(len(r) for r in mol.GetRingInfo().AtomRings())
    assert rings == [5, 6, 6, 8], rings
    benzo = [r for r in mol.GetRingInfo().AtomRings()
             if len(r) == 6 and all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in r)]
    assert len(benzo) == 2, 'expected two benzo rings'
    triazole = [r for r in mol.GetRingInfo().AtomRings() if len(r) == 5]
    assert sum(mol.GetAtomWithIdx(i).GetSymbol() == 'N' for i in triazole[0]) == 3

    heavy = mol.GetNumHeavyAtoms()
    peg_o = len(mol.GetSubstructMatches(Chem.MolFromSmarts('[CX4H2][OX2][CX4H2]')))
    assert peg_o >= PEG_UNITS, peg_o

    # Backbone alpha carbon: bears the free amine and the carboxyl.
    ca = mol.GetSubstructMatches(Chem.MolFromSmarts('[NX3;H2][CX4H1]([CX3](=O)[OX2H1])[CX4H2]'))
    assert len(ca) == 1, ca
    amine_idx = ca[0][0]
    # This amine is the atom bonded to the peptide C terminus in the fold input.
    mol.GetAtomWithIdx(amine_idx).SetProp('linker_role', 'peptide_bond_N')

    mol = Chem.AddHs(mol)
    mol = rdkit_utils.assign_atom_names_from_graph(mol, keep_existing_names=False)
    # The fused eight-membered DBCO ring plus a long flexible PEG tail defeats the
    # default embedding; use random-coordinate ETKDGv3 with a force-field cleanup.
    params = rd_all_chem.ETKDGv3()
    params.randomSeed = 27852
    params.useRandomCoords = True
    params.maxIterations = 2000
    params.useSmallRingTorsions = True
    params.useMacrocycleTorsions = True
    assert rd_all_chem.EmbedMolecule(mol, params) == 0, 'conformer embedding failed'
    if rd_all_chem.MMFFHasAllMoleculeParams(mol):
        rd_all_chem.MMFFOptimizeMolecule(mol, maxIters=2000)
    else:
        rd_all_chem.UFFOptimizeMolecule(mol, maxIters=2000)
    coords = mol.GetConformer().GetPositions()
    assert np.isfinite(coords).all()

    amine = next(a for a in mol.GetAtoms()
                 if a.HasProp('linker_role') and a.GetProp('linker_role') == 'peptide_bond_N')
    amine_name = amine.GetProp('atom_name')

    cif = rdkit_utils.mol_to_ccd_cif(mol, component_id=CODE)
    data = {k: list(v) for k, v in cif.items()}
    data['_chem_comp.name'] = [
        'C-terminal L-lysine with side-chain triazole from DBCO strain-promoted '
        'click, propanamide spacer and 12-unit methoxy-PEG stub']
    data['_chem_comp.type'] = ['non-polymer']
    data['_chem_comp.formula'] = [rdMolDescriptors.CalcMolFormula(mol)]
    data['_chem_comp.formula_weight'] = [str(Descriptors.MolWt(mol))]
    data['_chem_comp.mon_nstd_parent_comp_id'] = ['LYS']
    data['_chem_comp.pdbx_synonyms'] = ['?']
    out = cif_dict.CifDict(data)

    # Round-trip through the same reader AlphaFold 3 uses for user CCD components.
    check = rdkit_utils.mol_from_ccd_cif(out)
    assert check.GetNumHeavyAtoms() == heavy, (check.GetNumHeavyAtoms(), heavy)

    text = out.to_string()
    with open(sys.argv[1], 'w') as handle:
        handle.write(text)
    print(json.dumps({
        'code': CODE,
        'smiles': SMILES,
        'peg_units': PEG_UNITS,
        'heavy_atoms': heavy,
        'formula': data['_chem_comp.formula'][0],
        'formal_charge': 0,
        'ring_sizes': rings,
        'peptide_bond_atom': amine_name,
        'conformer': 'RDKit ETKDGv3 random-coords + force-field cleanup, seed 27852',
        'min_interatomic_A': round(float(min(
            np.linalg.norm(coords[i]-coords[j])
            for i in range(len(coords)) for j in range(i+1, len(coords)))), 3),
        'roundtrip_heavy_atoms': check.GetNumHeavyAtoms(),
    }))


if __name__ == '__main__':
    main()
