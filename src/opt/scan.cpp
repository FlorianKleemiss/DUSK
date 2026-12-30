// Relaxed scans along one internal coordinate (dusk/scan.hpp): minimisations with OptOptions::hold, one after the other.
#include "dusk/scan.hpp"

#include <cmath>
#include <optional>
#include <stdexcept>

#include "dusk/ecp.hpp"
#include "opt/internals.hpp"
#include "opt/warm_start.hpp"

namespace dusk {

RelaxedScan relaxed_scan(const Molecule& start, const EnergyGradientFunction& f, const RelaxedScanOptions& so) {
  if (so.points < 2 || !(so.from != so.to) || !std::isfinite(so.from) || !std::isfinite(so.to))
    throw std::invalid_argument("relaxed_scan: at least 2 points between two different values");
  std::vector<int> Z;
  std::vector<double> x;
  for (const auto& a : start.atoms) Z.push_back(a.Z), x.insert(x.end(), a.position.begin(), a.position.end());
  const opt::Ic ic = opt::coordinate(so.atoms, x);
  for (double v : {so.from, so.to})
    if ((ic.type == opt::IcType::Bond && !(v > 0)) || (ic.type == opt::IcType::Angle && !(v > 0.087 && v < 3.054)))
      throw std::invalid_argument("relaxed_scan: a bond length must be positive, an angle between 5 and 175 degrees");
  RelaxedScan res;
  const auto point = [&](int k) {
    const double value = so.from + (so.to - so.from) * k / (so.points - 1);
    x = opt::with_value(ic, value, Z, std::move(x));
    Molecule m = start;
    for (std::size_t i = 0; i < Z.size(); ++i)
      for (std::size_t c = 0; c < 3; ++c) m.atoms[i].position[c] = x[3 * i + c];
    OptOptions oo = so.optimization;
    oo.hold = so.atoms;
    if (k != 0) oo.hessian = Matrix();  // one given belongs to the start
    const OptResult o = optimize(m, f, oo);
    RelaxedPoint p{value, o.molecule, o.energy, 0.0, o.converged, o.evaluations};
    x.clear();
    for (const auto& a : o.molecule.atoms) x.insert(x.end(), a.position.begin(), a.position.end());
    // at the minimum of all else g = force * d value / d x
    std::vector<double> b(x.size(), 0.0);
    opt::ic_derivative(ic, x, b.data());
    double gb = 0, bb = 0;
    for (std::size_t i = 0; i < b.size(); ++i) gb += o.gradient.a[i] * b[i], bb += b[i] * b[i];
    p.force = gb / bb;
    res.evaluations += o.evaluations;
    return p;
  };
  for (int k = 0; k < so.points; ++k) res.points.push_back(point(k));
  for (int k = so.points - 2; so.back && k >= 0; --k) {
    RelaxedPoint p = point(k);
    if (p.converged && (p.energy < res.points[(std::size_t)k].energy || !res.points[(std::size_t)k].converged)) res.points[(std::size_t)k] = std::move(p);
  }
  res.converged = true;
  for (const RelaxedPoint& p : res.points) res.converged = res.converged && p.converged;
  return res;
}

RelaxedScan relaxed_scan_scf(const Molecule& start, const SCFFactory& make, const RelaxedScanOptions& so, const EnergyGradientFunction& add) {
  if (!make) throw std::invalid_argument("relaxed_scan_scf: no SCF factory");
  std::optional<Wavefunction> prev;
  return relaxed_scan(start, [&](const Molecule& m) { return opt::evaluate_scf(m, make, prev, so.optimization.grid_response, add); }, so);
}

RelaxedScan relaxed_scan(const Molecule& start, const std::string& basis, const Options& o, const RelaxedScanOptions& so) {
  Molecule m0 = start;
  m0.ncore.clear();  // set_ecp sets it again
  return relaxed_scan_scf(m0, [&](const Molecule& m) {
    SCF scf(m, load_basis(m, basis), o);
    std::vector<bite::EcpCenter> ecp = load_ecp(m, basis);
    if (!ecp.empty()) scf.set_ecp(std::move(ecp));
    return scf;
  }, so);
}

}  // namespace dusk
