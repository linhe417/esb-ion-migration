"""Command-line interface.

  esb structure FILE [--ion Li] [--hops hops.csv] [--json]      every hop up to 7 A and the 3D percolation barrier
  esb neb INITIAL FINAL [--ion Li]                               one hop from the end images of an NEB calculation

FILE, INITIAL and FINAL are any format pymatgen reads (CIF, POSCAR, extxyz, ...). ESB values are in units of
e^2/(4 pi eps0 * 1 A) = 14.40 eV and are a ranking score, not a barrier in eV.
"""
import argparse
import csv
import json
import math
import sys
import warnings

from pymatgen.core import Structure


def _num(x):
    return None if isinstance(x, float) and math.isnan(x) else x


def main(argv=None):
    p = argparse.ArgumentParser(prog='esb', description='NEB-free electrostatic-steric barrier (ESB v1.0).')
    sub = p.add_subparsers(dest='cmd', required=True)
    a = sub.add_parser('structure', help='all hops of a crystal structure and the structure-level 3D barrier')
    a.add_argument('file'); a.add_argument('--ion', default='Li', choices=['Li', 'Na', 'K', 'Mg'])
    a.add_argument('--hops', help='write per-hop values to this CSV file'); a.add_argument('--json', action='store_true', help='print JSON')
    b = sub.add_parser('neb', help='one hop from the initial and final NEB images')
    b.add_argument('initial'); b.add_argument('final'); b.add_argument('--ion', default='Li', choices=['Li', 'Na', 'K', 'Mg'])
    args = p.parse_args(argv)
    warnings.filterwarnings('ignore')
    if args.cmd == 'structure':
        from .structure import esb_structure
        hops, summ = esb_structure(Structure.from_file(args.file), args.ion)
        if args.hops:
            with open(args.hops, 'w', newline='') as f:
                w = csv.writer(f); w.writerow(['site_i', 'site_j', 'image', 'hop_length_A', 'esb', 'esb_electrostatic_only', 'computed_as'])
                for h in sorted(hops, key=lambda h: h['esb']):
                    w.writerow([h['site_i'], h['site_j'], ' '.join(map(str, h['image'])), f"{h['hop_length']:.4f}", f"{h['esb']:.6f}",
                                f"{h['esb_electrostatic_only']:.6f}", f"{h['equivalent_to'][0]}-{h['equivalent_to'][1]}"])
        if args.json:
            print(json.dumps({k: _num(v) for k, v in summ.items()}, indent=1))
        else:
            e3 = summ['esb_3d']
            print(f"{summ['formula']}  ion {args.ion}  hops {summ['n_hops']} ({summ['n_unique_hops']} unique)  "
                  f"ESB_3D = {'no 3D network within 7 A' if math.isnan(e3) else f'{e3:.4f}'}")
    else:
        from .neb import esb_neb
        r = esb_neb(Structure.from_file(args.initial), Structure.from_file(args.final), args.ion)
        print(json.dumps(r, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
