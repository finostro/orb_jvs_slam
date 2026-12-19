/*
 * Software License Agreement (New BSD License)
 *
 * Copyright (c) 2013, Keith Leung, Felipe Inostroza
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


#include <gtsam/geometry/Pose3.h>
#include <gtsam/geometry/Point3.h>
#include <gtsam/geometry/Cal3_S2.h>
#include <gtsam/geometry/Cal3_S2Stereo.h>
#include <gtsam/geometry/StereoCamera.h>
#include <gtsam/slam/StereoFactor.h>
#include <gtsam/slam/ProjectionFactor.h>

#include <cstdint>
#include <opencv2/core/core.hpp>
#include <vector>
#include <external/ORBextractor.h>
#include <ORB.hpp>

 namespace rfs
{
 class OrbslamMapPoint;

    enum class MeasType : uint8_t { STEREO = 0, MONO_LEFT = 1, MONO_RIGHT = 2 };

    class OrbslamPose
    {

    public:
        typedef gtsam::Point3 PointType;
        typedef gtsam::Pose3 PoseType;
        typedef gtsam::GenericStereoFactor<gtsam::Pose3,gtsam::Point3> StereoMeasurementEdge;
        typedef gtsam::GenericProjectionFactor<gtsam::Pose3,gtsam::Point3,gtsam::Cal3_S2> MonoMeasurementEdge;

        PoseType pose; //  this is the common interpretation. as in ros TF 

        // Scale
         int mnScaleLevels;
         float mfScaleFactor;
         float mfLogScaleFactor;
         std::vector<float> mvScaleFactors;
         std::vector<float> mvLevelSigma2;
         std::vector<float> mvInvLevelSigma2;

        //timestamp
        double stamp;

        int id; // this is k 
        // iskeypose

        bool isKeypose;
        int referenceKeypose;
        PoseType transformFromReferenceKeypose;
        // image bounds

        double mnMinX;
        double mnMaxX;
        double mnMinY;
        double mnMaxY;

        //ORB

        // keypoints detected
        std::vector<cv::KeyPoint> keypoints_left, keypoints_right;

        std::vector< ORBDescriptor>  descriptors_left, descriptors_right;

        std::vector<float> uRight;
        std::vector<float> depth;
        std::vector<Eigen::Vector3d> point_camera_frame;

        std::vector<cv::DMatch> matches_left_to_right;




        std::vector<int> fov_; /**< indices of landmarks in field of view at time k */
        std::vector<int> predicted_scales; /**< predicted scales */
        std::vector<uint8_t> fov_vis; /**< mono modes: per fov_ entry, bit 0 = left cam frustum, bit 1 = right cam frustum */
        std::vector<double> fov_pd; /**< PD of each fov_ landmark, filled only when PD depends on the viewing angle */
        std::vector<double> fov_rho; /**< visHMM, window poses: P(visible) of each fov_ landmark given its track without this frame */
        std::vector<int> fov_abin; /**< visHMM, window poses: viewing-angle bin of each fov_ landmark */

        std::vector<gtsam::NoiseModelFactor::shared_ptr> Z_; /**< Measurement edges stored, in order to set data association and add to graph later */
        
        std::vector<gtsam::StereoPoint2> stereo_points; /**< indexed by stereo match m in matches_left_to_right */
        std::vector<MeasType> meas_type; /**< mono modes: type of measurement nz */
        std::vector<int> meas_kp_idx; /**< mono modes: match index (STEREO) or keypoint index (MONO_LEFT / MONO_RIGHT) */
        std::vector<gtsam::Point2> mono_points; /**< mono modes: 2D pixel location of MONO_LEFT / MONO_RIGHT measurement nz */
        int numStereoMeas_ = 0; /**< number of leading STEREO measurements in Z_ */
        std::vector<int > initial_lm_id; /**< Landmark id of measueremen Spawned by this measurement */

        /**
         * @brief estimate if map point should be measured, as a stereo pair
         *
         * @param pMP  point to be measured (o not)
         * @param viewingCosLimit  view angle requirement
         * @return true  point is in field of view
         * @return false point should not be measured
         */
        bool isInFrustum(OrbslamMapPoint *pMP, float viewingCosLimit,  gtsam::StereoCamera &camera, double * predictedScale=NULL);

        /**
         * @brief per-camera frustum test: returns bitmask (bit 0 = left, bit 1 = right), 0 if outside both
         */
        uint8_t isInFrustumVis(OrbslamMapPoint *pMP, float viewingCosLimit, gtsam::StereoCamera &camera, double *predictedScale = NULL);


        /**
         *
         */
        OrbslamPose( );



        /**
         *  clone this pose , generating a new instance of each dynamically alocated object inside
         *
         * @return
         */
        OrbslamPose clone();

        /**
         *
         * @param other
         */
        OrbslamPose( const OrbslamPose &other);

    };

}
