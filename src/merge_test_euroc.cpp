// Offline merge test: rebuild the best hypothesis dumped by a finished run (map.csv, poses.csv, measurements.csv),
// optimize it and compute its weight, then move all detections of one landmark to another, optimize again and
// compute that weight.
#include "VectorGLMBSLAM6D.hpp"
#include <boost/program_options.hpp>
#include <tbb/global_control.h>
#include <memory>
#include <filesystem>
#include <unistd.h>
#include <yaml-cpp/yaml.h>

using Row = std::unordered_map<std::string, std::string>;

static std::vector<Row> readCsv(const std::string &path)
{
  std::ifstream f(path);
  if (!f)
    throw std::runtime_error("cannot open " + path);
  auto split = [](const std::string &s) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string cell;
    while (std::getline(ss, cell, ','))
      out.push_back(cell);
    if (!s.empty() && s.back() == ',')
      out.push_back("");
    return out;
  };
  std::string line;
  std::getline(f, line);
  auto header = split(line);
  std::vector<Row> rows;
  while (std::getline(f, line))
  {
    if (line.empty())
      continue;
    auto cells = split(line);
    Row r;
    for (size_t i = 0; i < header.size() && i < cells.size(); i++)
      r[header[i]] = cells[i];
    rows.push_back(std::move(r));
  }
  return rows;
}

struct Result
{
  double weight;
  std::vector<std::pair<std::string, double>> terms;
  int updates;
  double errorFirst, errorLast;
};

int main(int argc, char *argv[])
{
  std::string cfgFileName, pairsArg, dir, csvFile, gibbsFile;
  int maxUpdates;
  boost::program_options::options_description desc("Options");
  desc.add_options()
    ("help,h", "produce this help message")
    ("cfg,c", boost::program_options::value<std::string>(&cfgFileName)->required(), "configuration yaml file of the run")
    ("pairs,p", boost::program_options::value<std::string>(&pairsArg)->required(), "landmark id pairs a:b[,c:d...]; each is tested in both directions")
    ("dir,d", boost::program_options::value<std::string>(&dir)->default_value(""), "folder with the dump (default: resultFolder of the config)")
    ("updates,u", boost::program_options::value<int>(&maxUpdates)->default_value(50), "maximum extra iSAM2 updates after the first")
    ("csv", boost::program_options::value<std::string>(&csvFile)->default_value(""), "also write one row per tested merge (first row: the rebuilt dump, with absolute terms)")
    ("gibbs", boost::program_options::value<std::string>(&gibbsFile)->default_value(""), "write, for each detection of src in each pair direction, its sampleDA candidates and the probability of switching to dst in the rebuilt dump")
    ("gibbs-only", "with --gibbs, skip the merge weight tests");
  rclcpp::init(argc, argv);
  auto args = rclcpp::remove_ros_arguments(argc, argv);
  std::vector<const char *> argvNoRos;
  for (auto &a : args)
    argvNoRos.push_back(a.c_str());
  boost::program_options::variables_map vm;
  boost::program_options::store(boost::program_options::parse_command_line(argvNoRos.size(), argvNoRos.data(), desc), vm);
  if (vm.count("help"))
  {
    std::cout << desc << "\n";
    return 1;
  }
  boost::program_options::notify(vm);

  std::vector<std::pair<int, int>> pairs;
  {
    std::stringstream ss(pairsArg);
    std::string p;
    while (std::getline(ss, p, ','))
    {
      auto colon = p.find(':');
      pairs.push_back({std::stoi(p.substr(0, colon)), std::stoi(p.substr(colon + 1))});
    }
  }

  // loadConfig truncates resultFolder/trace.csv, so point resultFolder at a scratch folder
  YAML::Node node = YAML::LoadFile(cfgFileName);
  if (dir.empty())
    dir = node["resultFolder"].as<std::string>();
  auto scratch = std::filesystem::temp_directory_path() / ("merge_test_" + std::to_string(getpid()));
  std::filesystem::create_directories(scratch);
  node["resultFolder"] = scratch.string();
  std::ofstream(scratch / "config.yaml") << node;

  rfs::VectorGLMBSLAM6D vglmb;
  vglmb.loadConfig((scratch / "config.yaml").string());
  vglmb.config.numComponents_ = 1;
  std::unique_ptr<tbb::global_control> tbbLimit;
  if (vglmb.config.tbbMaxThreads_ > 0)
    tbbLimit = std::make_unique<tbb::global_control>(tbb::global_control::max_allowed_parallelism, vglmb.config.tbbMaxThreads_);
  rfs::initializeGaussianGenerators();
  vglmb.loadEuroc();
  const int numPoses = vglmb.initial_component_.poses_.size();

  // the dump
  auto poseRows = readCsv(dir + "/poses.csv");
  const int maxpose = poseRows.size();
  std::vector<gtsam::Pose3> poses(maxpose);
  std::vector<bool> isKeypose(maxpose);
  for (auto &r : poseRows)
  {
    int k = std::stoi(r["k"]);
    isKeypose[k] = std::stoi(r["isKeypose"]);
    poses[k] = gtsam::Pose3(gtsam::Rot3::Quaternion(std::stod(r["cqw"]), std::stod(r["cqx"]), std::stod(r["cqy"]), std::stod(r["cqz"])),
                            gtsam::Point3(std::stod(r["cx"]), std::stod(r["cy"]), std::stod(r["cz"])));
  }
  std::map<int, Eigen::Vector3d> lmPos;
  for (auto &r : readCsv(dir + "/map.csv"))
    lmPos[std::stoi(r["lm"])] = Eigen::Vector3d(std::stod(r["x"]), std::stod(r["y"]), std::stod(r["z"]));
  rfs::VectorGLMBComponent6D::BimapType da(numPoses);
  std::map<std::pair<int, int>, int> octave;
  int lastDetection = 0;
  for (auto &r : readCsv(dir + "/measurements.csv"))
  {
    int k = std::stoi(r["k"]), nz = std::stoi(r["nz"]), lm = std::stoi(r["lm"]);
    octave[{k, nz}] = std::stoi(r["octave"]);
    if (lm < 0)
      continue;
    da[k].insert(rfs::VectorGLMBComponent6D::FrameBimap::value_type(nz, lm));
    lastDetection = std::max(lastDetection, k);
  }

  // adaptiveKeypose: the promoted frames, in promotion order, from the run's keyframes.csv (needs kfLog)
  std::vector<int> promoted;
  if (vglmb.config.adaptiveKeypose_)
  {
    if (!std::ifstream(dir + "/keyframes.csv").good())
    {
      std::cerr << "adaptiveKeypose: " << dir << "/keyframes.csv is missing, rerun with kfLog: true\n";
      return 1;
    }
    for (auto &r : readCsv(dir + "/keyframes.csv"))
    {
      int k = std::stoi(r["k"]);
      if (k > 0 && k < maxpose)
        promoted.push_back(k);
    }
  }
  auto promoteAll = [&]() {
    for (int k : promoted)
      vglmb.promoteKeypose(k);
  };
  if (vglmb.config.adaptiveKeypose_)
  {
    // keyposeIndices_ for daMinpose_ below
    vglmb.initComponents();
    promoteAll();
  }

  // window as run() had it at the dump
  vglmb.maxpose_ = maxpose;
  vglmb.minpose_ = std::max(0, std::min(maxpose - 2 * vglmb.config.numPosesToOptimize_, lastDetection - vglmb.config.numPosesToOptimize_));
  vglmb.daMinpose_ = vglmb.minpose_;
  if (vglmb.config.daExtraKeyposes_ > 0 && vglmb.minpose_ > 0)
  {
    if (vglmb.config.adaptiveKeypose_)
    {
      auto &K = vglmb.keyposeIndices_;
      int i = std::upper_bound(K.begin(), K.end(), vglmb.minpose_ - 1) - K.begin() - 1;
      vglmb.daMinpose_ = K[std::max(0, i - (vglmb.config.daExtraKeyposes_ - 1))];
    }
    else
      vglmb.daMinpose_ = std::max(0, (vglmb.minpose_ - 1) / vglmb.config.keypose_skip * vglmb.config.keypose_skip - (vglmb.config.daExtraKeyposes_ - 1) * vglmb.config.keypose_skip);
  }

  auto evaluate = [&](const rfs::VectorGLMBComponent6D::BimapType &assoc) {
    vglmb.deleteComponents();
    vglmb.initComponents();
    promoteAll();
    auto &c = vglmb.components_[0];
    c.maxpose_ = maxpose;
    for (int k = 0; k < maxpose; k++)
    {
      c.poses_[k].pose = poses[k];
      c.poses_[k].isKeypose = isKeypose[k];
    }
    for (int k = 0; k < maxpose; k++)
      if (!c.poses_[k].isKeypose)
      {
        c.poses_[k].referenceKeypose = vglmb.lastKeyposeBefore(k);
        c.poses_[k].transformFromReferenceKeypose = c.poses_[c.poses_[k].referenceKeypose].pose.transformPoseTo(c.poses_[k].pose);
      }
    vglmb.changeDA(c, assoc);
    for (auto &lm : c.landmarks_)
      if (lmPos.count(lm.id))
        lm.position = lmPos[lm.id];
    vglmb.moveBirth(c);
    vglmb.updateMetaStates(c);
    vglmb.updateFoV(c);
    vglmb.updateGraph(c);
    c.isam_result = vglmb.isamUpdate(c);
    Result res;
    res.errorFirst = res.errorLast = c.isam->getFactorsUnsafe().error(c.isam->calculateEstimate());
    res.updates = 0;
    // iterate until the graph error settles
    for (int i = 0; i < maxUpdates; i++)
    {
      c.isam->update();
      double e = c.isam->getFactorsUnsafe().error(c.isam->calculateEstimate());
      res.updates++;
      bool settled = std::abs(res.errorLast - e) < 1e-6 * std::max(1.0, std::abs(e));
      res.errorLast = e;
      if (settled)
        break;
    }
    c.current_estimate.reset(vglmb.isamEstimate(c));
    vglmb.loadEstimate(c);
    vglmb.moveBirth(c);
    vglmb.updateMetaStates(c);
    vglmb.updateFoV(c);
    vglmb.calculateWeight(c);
    res.weight = c.logweight_;
    res.terms = c.weightTerms_;
    return res;
  };

  // weight the run logged for the dumped component: the dump follows the iteration before each multiple of dumpDetections
  double runWeight = -std::numeric_limits<double>::infinity();
  int dumpIter = -1;
  {
    auto trace = readCsv(dir + "/trace.csv");
    int last = trace.empty() ? -1 : std::stoi(trace.back()["iteration"]);
    int every = std::max<int>(1, vglmb.config.dumpDetections_);
    dumpIter = (last + 1) / every * every - 1;
    for (auto &r : trace)
      if (std::stoi(r["iteration"]) == dumpIter)
        runWeight = std::max(runWeight, std::stod(r["logweight"]));
  }

  auto base = evaluate(da);
  if (!gibbsFile.empty())
  {
    // as sampleDA: candidates whose slot in frame k is held by another measurement are skipped, unborn landmarks are left out
    auto &c = vglmb.components_[0];
    vglmb.updateDAProbs(c, vglmb.daMinpose_, maxpose);
    const int lmId0 = c.landmarks_[0].id;
    auto holds = [&](int k, int lm, int nz) {
      for (auto r = c.DA_bimap_[k].right.equal_range(lm); r.first != r.second; ++r.first)
        if (r.first->second != nz && (!vglmb.multiOctave() || vglmb.measOctave(c.poses_[k], r.first->second) == vglmb.measOctave(c.poses_[k], nz)))
          return true;
      return false;
    };
    // the terms updateDAProbs scores a (measurement, landmark) pair with; gate: 0 passes, 1 not in FoV, 2 behind, 3 pixel gate, 4 scale gate, 5 descriptor gate
    struct Score
    {
      int gate = 0;
      double errPx = NAN, scaleDiff = NAN, descBits = NAN, pd = NAN;
    };
    auto score = [&](int k, int nz, int lmId) {
      Score s;
      auto &pose = c.poses_[k];
      auto &lm = c.landmarks_[lmId - lmId0];
      auto f = std::find(pose.fov_.begin(), pose.fov_.end(), lmId);
      if (f == pose.fov_.end())
        return s.gate = 1, s;
      int fovIdx = f - pose.fov_.begin();
      auto pc = pose.pose.transformTo(lm.position);
      if (pc[2] < 0)
        return s.gate = 2, s;
      auto pred = c.camera.project(pc);
      auto &z = pose.stereo_points[nz];
      s.errPx = (z - pred).vector().norm();
      int oct = vglmb.measOctave(pose, nz);
      s.scaleDiff = std::abs(pose.predicted_scales[fovIdx] - oct);
      double dl = vglmb.descLogLik(pose, nz, lm, s.scaleDiff, true);
      s.descBits = dl / rfs::ORBDescriptor::logWeightPerBit;
      s.pd = vglmb.logOddsSlotPD(pose.fov_pd[fovIdx], oct - pose.predicted_scales[fovIdx]);
      if (std::abs(z.uL() - pred.uL()) > 50 || std::abs(z.v() - pred.v()) > 50 || s.errPx > 50)
        s.gate = 3;
      else if (s.scaleDiff > 3)
        s.gate = 4;
      else if (!std::isfinite(dl))
        s.gate = 5;
      return s;
    };
    std::ofstream g(gibbsFile);
    g << std::setprecision(8) << "src,dst,k,nz,octave,srcDet,cand,clash,birthLock,nAllowed,l_src,l_dst,l_clutter,p_src,p_dst,p_clutter,"
      << "gate_src,err_src,sd_src,bits_src,pd_src,gate_dst,err_dst,sd_dst,bits_dst,pd_dst\n";
    for (auto [a, b] : pairs)
      for (auto [src, dst] : {std::make_pair(a, b), std::make_pair(b, a)})
      {
        if (!lmPos.count(src) || !lmPos.count(dst))
          continue;
        auto &S = c.landmarks_[src - lmId0];
        for (int k = vglmb.daMinpose_; k < maxpose; k++)
          for (auto r = c.DA_bimap_[k].right.equal_range(src); r.first != r.second; ++r.first)
          {
            int nz = r.first->second;
            bool clash = holds(k, dst, nz), birthLock = S.numDetections_ > 1 && nz == S.birthMatch && S.birthPose == &c.poses_[k], cand = false;
            const double nan = std::numeric_limits<double>::quiet_NaN();
            double lSrc = nan, lDst = nan, lClutter = nan;
            std::vector<std::pair<int, double>> allowed;
            if (nz < (int)c.DAProbs_[k].size())
              for (size_t i = 0; i < c.DAProbs_[k][nz].i.size(); i++)
              {
                int id = c.DAProbs_[k][nz].i[i];
                double l = c.DAProbs_[k][nz].l[i];
                if (id == -5)
                  lClutter = l;
                else if (id == src)
                {
                  if (S.numDetections_ == 1)
                    l += vglmb.config.logExistenceOdds + vglmb.lmLogMiss(S);
                  lSrc = l;
                }
                else
                {
                  if (id == dst)
                    cand = true, lDst = l;
                  if (c.landmarks_[id - lmId0].numDetections_ == 0 || holds(k, id, nz))
                    continue;
                }
                allowed.push_back({id, l});
              }
            double mx = -std::numeric_limits<double>::infinity(), sum = 0;
            for (auto &x : allowed)
              mx = std::max(mx, x.second);
            for (auto &x : allowed)
              sum += std::exp(x.second - mx);
            auto prob = [&](int id) {
              for (auto &x : allowed)
                if (x.first == id)
                  return std::exp(x.second - mx) / sum;
              return 0.0;
            };
            g << src << "," << dst << "," << k << "," << nz << "," << vglmb.measOctave(c.poses_[k], nz) << "," << S.numDetections_ << "," << cand << "," << clash << "," << birthLock << ","
              << allowed.size() << "," << lSrc << "," << lDst << "," << lClutter << "," << (birthLock ? 1.0 : prob(src)) << "," << (birthLock ? 0.0 : prob(dst)) << "," << (birthLock ? 0.0 : prob(-5));
            for (int id : {src, dst})
            {
              auto s = score(k, nz, id);
              g << "," << s.gate << "," << s.errPx << "," << s.scaleDiff << "," << s.descBits << "," << s.pd;
            }
            g << "\n";
          }
      }
  }
  std::ostringstream out;
  out << std::setprecision(12);
  auto termLine = [&](const Result &r, const Result *ref) {
    for (auto &[name, v] : r.terms)
    {
      out << "    " << std::setw(10) << name << " " << std::setw(18) << v;
      if (ref)
        for (auto &[n2, v2] : ref->terms)
          if (n2 == name)
            out << "   delta " << v - v2;
      out << "\n";
    }
  };
  out << "dump: " << dir << " (maxpose " << maxpose << ", minpose " << vglmb.minpose_ << ", DA from frame " << vglmb.daMinpose_ << ")\n";
  out << "run weight of the best component at iteration " << dumpIter << ": " << runWeight << "\n";
  out << "rebuilt dump weight: " << base.weight << "  (graph error " << base.errorFirst << " -> " << base.errorLast << " in " << base.updates << " extra updates)\n";
  termLine(base, nullptr);
  std::ofstream csv;
  if (!csvFile.empty())
  {
    csv.open(csvFile);
    csv << std::setprecision(12) << "src,dst,moved,dropped,weight,delta,updates";
    for (auto &t : base.terms)
      csv << ",d_" << t.first;
    csv << "\n" << "-1,-1,0,0," << base.weight << ",0," << base.updates;
    for (auto &t : base.terms)
      csv << "," << t.second;
    csv << "\n";
  }

  for (auto [a, b] : vm.count("gibbs-only") ? decltype(pairs){} : pairs)
    for (auto [src, dst] : {std::make_pair(a, b), std::make_pair(b, a)})
    {
      out << "\nmerge #" << src << " -> #" << dst << ": ";
      if (!lmPos.count(src) || !lmPos.count(dst))
      {
        out << "landmark not in map.csv\n";
        continue;
      }
      auto merged = da;
      int moved = 0, dropped = 0;
      for (int k = 0; k < numPoses; k++)
      {
        std::vector<int> nzs;
        for (auto r = merged[k].right.equal_range(src); r.first != r.second; ++r.first)
          nzs.push_back(r.first->second);
        for (int nz : nzs)
        {
          // as moveDetections: a detection that lands on a detection of dst at the same octave (any octave without multiOctave) becomes clutter
          bool clash = false;
          for (auto r = merged[k].right.equal_range(dst); r.first != r.second; ++r.first)
            clash = clash || !vglmb.multiOctave() || octave[{k, r.first->second}] == octave[{k, nz}];
          auto it = merged[k].left.find(nz);
          if (clash)
          {
            merged[k].left.erase(it);
            dropped++;
          }
          else
          {
            merged[k].left.replace_data(it, dst);
            moved++;
          }
        }
      }
      auto r = evaluate(merged);
      out << moved << " detections moved, " << dropped << " dropped as same-octave clashes\n";
      out << "  weight " << r.weight << "   delta vs rebuilt dump " << r.weight - base.weight << "  (graph error " << r.errorFirst << " -> " << r.errorLast << " in " << r.updates << " extra updates)\n";
      termLine(r, &base);
      if (csv)
      {
        csv << src << "," << dst << "," << moved << "," << dropped << "," << r.weight << "," << r.weight - base.weight << "," << r.updates;
        for (size_t i = 0; i < r.terms.size(); i++)
          csv << "," << r.terms[i].second - base.terms[i].second;
        csv << "\n" << std::flush;
      }
    }
  std::cout << "\n===== merge test =====\n" << out.str();
  vglmb.deleteComponents();
  std::filesystem::remove_all(scratch);
  rclcpp::shutdown();
}
