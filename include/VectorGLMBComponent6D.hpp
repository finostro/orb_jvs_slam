
/*
 * Software License Agreement (New BSD License)
 *
 * Copyright (c) 2022, Felipe Inostroza
 * All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *     * Redistributions of source code must retain the above copyright
 *       notice, this list of conditions and the following disclaimer.
 *     * Redistributions in binary form must reproduce the above copyright
 *       notice, this list of conditions and the following disclaimer in the
 *       documentation and/or other materials provided with the distribution.
 *     * Neither the name of the Advanced Mining Technology Center (AMTC), the
 *       Universidad de Chile, nor the names of its contributors may be
 *       used to endorse or promote products derived from this software without
 *       specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
 * ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
 * WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE AMTC, UNIVERSIDAD DE CHILE, OR THE COPYRIGHT
 * HOLDERS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 * CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE
 * GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION)
 * HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
 * LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF
 * THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */


#pragma once

#include <algorithm>
#include <array>
#include <vector>
#include <boost/bimap.hpp>
#include <boost/bimap/multiset_of.hpp>
#include <boost/container/allocator.hpp>


#include <gtsam/base/CowPtr.h>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/geometry/Point3.h>
#include <gtsam/geometry/Cal3_S2.h>
#include <gtsam/geometry/Cal3_S2Stereo.h>
#include <gtsam/geometry/StereoCamera.h>
#include <gtsam/nonlinear/Values.h>
#include <gtsam/nonlinear/NonlinearEquality.h>
#include <gtsam/nonlinear/NonlinearFactorGraph.h>
#include <gtsam/nonlinear/LevenbergMarquardtOptimizer.h>
#include <gtsam/slam/StereoFactor.h>
#include <gtsam/slam/ProjectionFactor.h>
#include <gtsam/slam/BetweenFactor.h>
#include <gtsam/nonlinear/ISAM2.h>


#include "OrbslamMapPoint.hpp"
#include "OrbslamPose.hpp"


namespace rfs
{


/**
 *  The weight and index of a landmarks from which a measurement can come from
 */
struct AssociationProbability {
	int i; /**< index of a landmark */
	double l; /**< log probability of association*/
};
struct AssociationProbabilities {
	std::vector<int> i; /**< index of a landmark , index of measurement in reverse form*/
	std::vector<double> l; /**< log probability of association*/
};



/**
 * updateFoV state kept between calls. Each keypose row holds the landmarks whose visibility from it
 * is not robustly "out", computed against reference copies of the pose and landmark; an entry is
 * fragile when moving pose or landmark by up to the cache tolerance could change its result.
 */
struct FovCache {
	struct Entry {
		int lm;
		int scale;
		bool visible, fragile;
		uint8_t vis = 0; /**< mono modes: bit 0 = left, bit 1 = right */
	};
	struct Row {
		bool valid = false;
		bool frozen = false; /**< kept unchanged while before minpose (fovFreezeOld) */
		Eigen::Matrix3d R0;
		Eigen::Vector3d t0;
		std::vector<Entry> e; /**< sorted by landmark index */
	};
	struct Ref {
		bool valid = false;
		Eigen::Vector3d p0, n0;
		float minD0, maxD0, refD0;
	};
	std::vector<Row> rows;	   /**< by pose index */
	std::vector<Ref> lms;	   /**< by landmark index */
	std::vector<int> tracked;  /**< landmarks with a valid Ref, sorted */
	std::vector<int> candMark, changedMark;
	int stamp = 0;
	int maxValidRow = -1;
	long calls = 0, rowsSeen = 0, rowsRebuilt = 0, rowsFrozen = 0, lmsRefreshed = 0, fragileTests = 0, pairTests = 0, boundMisses = 0;
};

/**
 * Per-keypose copy-on-write index mapping stereo associations {k, nz, lmid} <-> iSAM2 factor index.
 * Preserves lexicographical (k, nz, lmid) iteration order while sharing untouched keyposes zero-copy
 * across cached IsamState snapshots and forked components.
 */
struct LandmarkEdgeIndex {
	struct Entry {
		int nz;
		int lmid;
		int factorIdx;
	};

	std::vector<gtsam::CowPtr<std::vector<Entry>>> byPose;
	gtsam::CowPtr<std::vector<std::array<int, 3>>> byFactor;

	void clear() {
		byPose.clear();
		byFactor.reset(std::vector<std::array<int, 3>>{});
	}

	int findLeft(int k, int nz, int lmid) const {
		if (k < 0 || k >= static_cast<int>(byPose.size()))
			return -1;
		const auto &v = byPose[k].read();
		auto it = std::lower_bound(
			v.begin(), v.end(), std::pair<int, int>{nz, lmid},
			[](const Entry &e, const std::pair<int, int> &key) {
				return e.nz < key.first || (e.nz == key.first && e.lmid < key.second);
			});
		if (it != v.end() && it->nz == nz && it->lmid == lmid)
			return it->factorIdx;
		return -1;
	}

	bool hasRight(int factorIdx) const {
		const auto &bf = byFactor.read();
		return factorIdx >= 0 && factorIdx < static_cast<int>(bf.size()) && bf[factorIdx][0] >= 0;
	}

	bool insert(int k, int nz, int lmid, int factorIdx) {
		if (hasRight(factorIdx))
			return false;
		if (k >= static_cast<int>(byPose.size()))
			byPose.resize(k + 1);
		auto &v = byPose[k].write();
		auto it = std::lower_bound(
			v.begin(), v.end(), std::pair<int, int>{nz, lmid},
			[](const Entry &e, const std::pair<int, int> &key) {
				return e.nz < key.first || (e.nz == key.first && e.lmid < key.second);
			});
		if (it != v.end() && it->nz == nz && it->lmid == lmid)
			return false;
		v.insert(it, Entry{nz, lmid, factorIdx});
		auto &bf = byFactor.write();
		if (factorIdx >= static_cast<int>(bf.size()))
			bf.resize(factorIdx + 1, {-1, -1, -1});
		bf[factorIdx] = {k, nz, lmid};
		return true;
	}

	bool eraseRight(int factorIdx) {
		if (!hasRight(factorIdx))
			return false;
		auto &bf = byFactor.write();
		const auto [k, nz, lmid] = bf[factorIdx];
		bf[factorIdx] = {-1, -1, -1};
		auto &v = byPose[k].write();
		auto it = std::lower_bound(
			v.begin(), v.end(), std::pair<int, int>{nz, lmid},
			[](const Entry &e, const std::pair<int, int> &key) {
				return e.nz < key.first || (e.nz == key.first && e.lmid < key.second);
			});
		if (it != v.end() && it->nz == nz && it->lmid == lmid) {
			v.erase(it);
			return true;
		}
		return false;
	}

	template <typename Fn>
	void forEach(Fn &&fn) const {
		for (int k = 0; k < static_cast<int>(byPose.size()); ++k) {
			for (const auto &e : byPose[k].read()) {
				fn(k, e.nz, e.lmid, e.factorIdx);
			}
		}
	}
};

/**
 * Struct to store a single component of a VGLMB , with its own g2o optimizer
 */
struct VectorGLMBComponent6D {
	typedef gtsam::Point3 PointType;
	typedef gtsam::Pose3 PoseType;
	typedef gtsam::GenericStereoFactor<gtsam::Pose3,gtsam::Point3> StereoMeasurementEdge;
	typedef gtsam::GenericProjectionFactor<gtsam::Pose3,gtsam::Point3,gtsam::Cal3_S2> MonoMeasurementEdge;
	typedef gtsam::BetweenFactor<gtsam::Pose3> OdometryEdge;
	// measurement nz -> landmark key; a landmark may hold several measurements of one frame (pdOctaveRatio, one per octave)
	typedef boost::bimap<int, boost::bimaps::multiset_of<int>, boost::container::allocator<int>> FrameBimap;
	typedef std::vector<FrameBimap>  BimapType;
	typedef boost::bimap<int, int> OdometryIndexMap;
	typedef boost::bimap<std::pair<int, int>, int> ImuIndexMap;



 	gtsam::NonlinearFactorGraph graph, new_edges;
	gtsam::FactorIndices removed_edges;


	gtsam::CowPtr<gtsam::Values> current_estimate;
	gtsam::Values new_nodes;
	std::shared_ptr<gtsam::ISAM2> isam;
	gtsam::ISAM2Result isam_result;

	PoseType initial_pose;


	gtsam::StereoCamera camera;


	BimapType DA_bimap_; /**< Bimap containing data association hypothesis at time k  */

	std::vector<std::vector<AssociationProbabilities> > DAProbs_; /**< DAProbs_ [k][nz] are is the association probabilities of measurement
	 nz at time k, used for switching using gibbs sampling*/
	std::vector<std::vector<AssociationProbabilities> > reverseDAProbs_; /**< same as before but from landmarks to measurements*/ 

	std::vector<OrbslamPose> poses_;
	std::vector<OrbslamPose*> keyposes_;
	std::vector<gtsam::NoiseModelFactor::shared_ptr> odometries_;
	gtsam::CowPtr<OdometryIndexMap> odometry_indices;
	gtsam::CowPtr<ImuIndexMap> imu_indices; /**< imu: (keypose a, next keypose b) -> iSAM2 factor index */
	std::map<int, gtsam::Vector3> imuVelPred; /**< imu: predicted velocity of the frames after the last associated one */
	
	std::vector<OrbslamMapPoint> landmarks_;
	std::vector<double> landmarksResetProb_, landmarksInitProb_;

	LandmarkEdgeIndex landmark_edge_indices;
	std::vector<char> lmInGraph; /**< maxRelDepthSigma: per landmark, whether it has been admitted to iSAM2 */

	double logweight_ = -std::numeric_limits<double>::infinity(),
			prevLogWeight_ = -std::numeric_limits<double>::infinity();
	double logDetH_ = 0; /**< log det of the factor-graph information matrix at the last calculateWeight */
	std::vector<std::pair<std::string, double>> weightTerms_; /**< the terms of logweight_ at the last calculateWeight */
	int numPoses_, numPoints_;
	bool reverted_ = false;
	std::vector<std::pair<int, int>> tomerge_; /**< proportional to probability of merge heuristic*/
	FovCache fovCache_;

    int maxpose_; /**< maximum pose to optimize to */




    void saveAsTUM(std::string filename, PoseType base_link_to_cam0_se3){
		std::ofstream file;
		file.open(filename);
		file << std::setprecision(20) ;

		for (int k =0; k<maxpose_; k++){
			auto &pose =poses_[k];
			PoseType p = pose.pose*base_link_to_cam0_se3.inverse();
			auto q = p.rotation().toQuaternion();
			
			file 	<< pose.stamp << " "
					<< p.translation().x() << " "
					<< p.translation().y() << " "
					<< p.translation().z() << " "
					<< q.x() << " "
					<< q.y() << " "
					<< q.z() << " "
					<< q.w() << "\n";
		}

	}

	VectorGLMBComponent6D(gtsam::Cal3_S2Stereo::shared_ptr stereo_calibration ):
	camera( PoseType(), stereo_calibration){
		
	}

	VectorGLMBComponent6D(){
		
	}



};

}
