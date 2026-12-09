#ifndef PGEN_AIC_HPP_
#define PGEN_AIC_HPP_

//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file aic.hpp
//  \brief AIC pgen utilities: tabulated Ye(rho), smooth Hermite Ye(rho) transition.
//         Reuses VectorPotential and Ye_of_rho from pgen/ccsn.hpp.

#include <math.h>

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "athena.hpp"
#include "parameter_input.hpp"
#include "pgen/ccsn.hpp"

//----------------------------------------------------------------------------------------
//! \class YeTable
//  \brief Read and interpolate tabulated (log10_rho_cgs, Ye) for AIC deleptonization.
//         Storage in Kokkos::View for GPU access.
class YeTable {
 public:
  YeTable() : siz(0) {}

  void LoadFromFile(const std::string &filename) {
    if (filename.empty()) {
      std::cerr << "### FATAL: Ye_rho_table was not specified" << std::endl;
      std::exit(EXIT_FAILURE);
    }
    std::ifstream file(filename);
    if (!file.is_open()) {
      std::cerr << "### FATAL: Could not open Ye-rho table: " << filename
                << std::endl;
      std::exit(EXIT_FAILURE);
    }
    std::vector<Real> h_rho, h_ye;
    Real rho_val, ye_val;
    while (file >> rho_val >> ye_val) {
      h_rho.push_back(rho_val);
      h_ye.push_back(ye_val);
    }
    file.close();
    if (h_rho.size() < 2) {
      std::cerr << "### FATAL: Ye-rho table must contain at least two points"
                << std::endl;
      std::exit(EXIT_FAILURE);
    }
    siz = static_cast<int>(h_rho.size());
    d_rho = Kokkos::View<Real *>("YeTable::rho", siz);
    d_ye  = Kokkos::View<Real *>("YeTable::ye", siz);
    auto h_rho_m = Kokkos::create_mirror_view(d_rho);
    auto h_ye_m  = Kokkos::create_mirror_view(d_ye);
    for (int i = 0; i < siz; ++i) {
      h_rho_m(i) = h_rho[i];
      h_ye_m(i)  = h_ye[i];
    }
    Kokkos::deep_copy(d_rho, h_rho_m);
    Kokkos::deep_copy(d_ye, h_ye_m);
  }

  template <class View1D>
  KOKKOS_INLINE_FUNCTION
  static Real Eval(const View1D &d_rho,
                   const View1D &d_ye,
                   int siz, Real rho_cgs) {
    Real const log10_rho_cgs = log10(rho_cgs);
    if (log10_rho_cgs <= d_rho(0)) {
      return d_ye(0);
    }
    if (log10_rho_cgs >= d_rho(siz - 1)) {
      return d_ye(siz - 1);
    }
    int lo = 0, hi = siz;
    while (lo < hi) {
      int mid = (lo + hi) / 2;
      if (d_rho(mid) < log10_rho_cgs) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }
    int idx = lo;
    if (idx <= 0) idx = 1;
    Real rho1 = d_rho(idx - 1);
    Real rho2 = d_rho(idx);
    Real ye1  = d_ye(idx - 1);
    Real ye2  = d_ye(idx);
    Real f    = (log10_rho_cgs - rho1) / (rho2 - rho1);
    return fmin(ye1, ye1 + f * (ye2 - ye1));
  }

  Kokkos::View<Real *> d_rho;
  Kokkos::View<Real *> d_ye;
  int siz;
};

//----------------------------------------------------------------------------------------
//! \fn Ye_of_rho_aic
//  \brief Evaluate Ye(rho_cgs) using either tabulated Ye(rho) or Liebendoerfer
//         parameterization (with optional C^1 cubic Hermite smoothing).
template <class View1D>
KOKKOS_INLINE_FUNCTION
Real Ye_of_rho_aic(Real rho_cgs,
                   bool use_table,
                   const View1D &d_rho,
                   const View1D &d_ye,
                   int table_siz,
                   Real log10_rho1, Real log10_rho2,
                   Real Ye_2, Real Ye_c, Real Ye_H,
                   bool smooth_ye_of_rho, Real delta_log10_rho) {
  if (use_table) {
    return YeTable::Eval(d_rho, d_ye, table_siz, rho_cgs);
  }

  if (!smooth_ye_of_rho) {
    return Ye_of_rho(rho_cgs, log10_rho1, log10_rho2, Ye_2, Ye_c, Ye_H);
  }

  Real const Ye_1 = 0.5;
  Real const log10_rho = log10(rho_cgs);
  if (log10_rho <= log10_rho1) {
    return Ye_1;
  }

  Real const rho_start = log10_rho1;
  Real const rho_end   = log10_rho1 + delta_log10_rho;
  if (log10_rho >= rho_end) {
    return Ye_of_rho(rho_cgs, log10_rho1, log10_rho2, Ye_2, Ye_c, Ye_H);
  }

  // Cubic Hermite interpolation in [rho_start, rho_end]
  Real const L = delta_log10_rho;
  Real const y_start = Ye_1;
  Real const d_start = 0.0;

  Real const rho_end_cgs = pow(10.0, rho_end);
  Real const y_end = Ye_of_rho(rho_end_cgs, log10_rho1, log10_rho2, Ye_2, Ye_c, Ye_H);
  Real const eps = 1e-5;
  Real const d_end = (Ye_of_rho(pow(10.0, rho_end + eps), log10_rho1, log10_rho2,
                                Ye_2, Ye_c, Ye_H) -
                      Ye_of_rho(pow(10.0, rho_end - eps), log10_rho1, log10_rho2,
                                Ye_2, Ye_c, Ye_H)) / (2.0 * eps);

  Real const u  = (log10_rho - rho_start) / L;
  Real const u2 = u * u;
  Real const u3 = u2 * u;

  Real const h00 =  2.0 * u3 - 3.0 * u2 + 1.0;
  Real const h10 =        u3 - 2.0 * u2 + u;
  Real const h01 = -2.0 * u3 + 3.0 * u2;
  Real const h11 =        u3 -       u2;

  return h00 * y_start + h10 * (L * d_start) + h01 * y_end + h11 * (L * d_end);
}

#endif  // PGEN_AIC_HPP_
