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
#include <gtsam/geometry/Cal3_S2Stereo.h>
#include <gtsam/geometry/StereoCamera.h>
#include <gtsam/slam/StereoFactor.h>

#include <opencv2/core/core.hpp>
#include <ORB.hpp>

namespace rfs
{
	class OrbslamPose;




    class OrbslamMapPoint
    {

    public:
        typedef gtsam::Point3 PointType;
        typedef gtsam::Pose3 PoseType;
        typedef gtsam::GenericStereoFactor<gtsam::Pose3,gtsam::Point3> StereoMeasurementEdge;


        PointType position;
        int numDetections_;
        bool hasBirthDesc_ = false; /**< descriptor and scaleDesc hold the birth values (set by updateMetaStates) */
        int numFoV_;
        double sumLogMiss_ = 0; /**< sum of log(1-PD) over the keyposes whose FoV holds this landmark, when PD depends on the viewing angle */
        double visLogLik_ = 0, visLogMiss_ = 0; /**< visHMM: log-likelihood of the detection track, as associated and with every frame a miss */
        int id;
        double birthTime_;
        double maxDetectionTime;
        // creation
        int  birthMatch; /**< stereo match index in birthPose->matches_left_to_right */
        int  birthMeas = -1; /**< stereo measurement index in birthPose->Z_ (none / additional modes) */
        int  birthMeasL = -1; /**< left mono measurement index in birthPose->Z_ (split mode) */
        int  birthMeasR = -1; /**< right mono measurement index in birthPose->Z_ (split mode) */
        OrbslamPose *birthPose;

        std::multiset<int> is_detected; /**< frame k once per associated measurement */
        void eraseDetection(int k)
        {
            auto it = is_detected.find(k);
            if (it != is_detected.end())
                is_detected.erase(it);
        }

        // Mean viewing direction
        Eigen::Vector3d normalVector;

        // Best descriptor to fast matching
        ORBDescriptor descriptor;
        std::vector<std::pair<int, ORBDescriptor>> scaleDesc; /**< scaleDescriptors: (level-0 distance bin, majority descriptor of the detections in that bin), sorted by bin */

        // Scale invariance distances
        float mfMinDistance;
        float mfMaxDistance;
        float mfScaleRefDistance; /**< predictScale gives level 0 at this distance */

        //hessian
        Eigen::Matrix<double, 3 , 3 > hessian;

        /** updateMetaStates cache: results that depend only on the associated measurements (sig, n) and their scale bins */
        struct MetaCache
        {
            std::vector<std::pair<int, int>> sig; // (k, nz) in iteration order
            int n = -1;                           // numDetections_
            ORBDescriptor desc;                   // majority descriptor
            int maxDist = 0;                      // max left+right distance to desc
            std::vector<int> bins;                // scale bin per measurement
            std::vector<std::pair<int, ORBDescriptor>> scaleDesc;
            int modeBin = 0;
            int modeN = 0;
            bool geomValid = false;
            Eigen::Vector3d lastPos = Eigen::Vector3d::Zero();
            std::vector<Eigen::Vector3d> lastPoseT;
        } meta_;


        int predictScale(double dist, OrbslamPose *pPose);

        





    };

}
