function [AgentDistnext]=TransitionPath_FHorz_substeps_Step3tt_IterAgentDist(AgentDist,PolicyForAgentDistIter_tt,PolicyProbs_tt,tt,N_a,N_z,N_e,N_j,N_probs,pi_z_J,pi_z_J_sim,pi_e_J,pi_e_J_sim,II1,II2,exceptlastj,exceptfirstj,justfirstj,jequalOneDist,transpathoptions,simoptions)
% PolicyForAgentDistIter_tt and PolicyProbs_tt are this period's (Step2 is called period by period), tt is only used for the
% shocks when they vary over the path

if ~isfield(simoptions,'gpusparse')
    simoptions.gpusparse=0; % =0 iterate the agent dist with sparse cpu matrices, =1 sparse gpu matrices, =2 full gpu matrices
end

if N_z>0 && transpathoptions.zpathtrivial==0
    if simoptions.fastOLG==0
        pi_z_J=transpathoptions.pi_z_J_T(:,:,:,tt);
    else
        pi_z_J_sim=transpathoptions.pi_z_J_sim_T{tt};
    end
end
if N_e>0 && transpathoptions.epathtrivial==0
    if simoptions.fastOLG==0
        pi_e_J=transpathoptions.pi_e_J_T(:,:,tt);
    else
        pi_e_J_sim=transpathoptions.pi_e_J_sim_T(:,:,tt);
    end
end

if N_z==0 && N_e==0
    if simoptions.fastOLG==0
        % PolicyaprimePath_slowOLG
        if N_probs==1
            AgentDistnext=AgentDist_FHorz_TPath_SingleStep_Iteration_noz_raw(AgentDist,PolicyForAgentDistIter_tt,N_a,N_j,II1,II2,jequalOneDist,simoptions.gpusparse);
        else
            AgentDistnext=AgentDist_FHorz_TPath_SingleStep_Iteration_nProbs_noz_raw(AgentDist,PolicyForAgentDistIter_tt,PolicyProbs_tt,N_a,N_j,II1,jequalOneDist,simoptions.gpusparse);
        end
    else % simoptions.fastOLG==1
        % PolicyaprimejPath
        if N_probs==1
            AgentDistnext=AgentDist_FHorz_TPath_SingleStep_IterFast_noz_raw(AgentDist,PolicyForAgentDistIter_tt,N_a,N_j,II1,II2,jequalOneDist,simoptions.gpusparse);
        else
            AgentDistnext=AgentDist_FHorz_TPath_SingleStep_IterFast_nProbs_noz_raw(AgentDist,PolicyForAgentDistIter_tt,PolicyProbs_tt,N_a,N_j,II1,jequalOneDist,simoptions.gpusparse);
        end
    end
elseif N_z>0 && N_e==0
    if simoptions.fastOLG==0
        % PolicyaprimezPath_slowOLG
        if N_probs==1
            AgentDistnext=AgentDist_FHorz_TPath_SingleStep_Iteration_raw(AgentDist,PolicyForAgentDistIter_tt,N_a,N_z,N_j,pi_z_J,II1,II2,jequalOneDist,simoptions.gpusparse);
        else
            AgentDistnext=AgentDist_FHorz_TPath_SingleStep_Iteration_nProbs_raw(AgentDist,PolicyForAgentDistIter_tt,PolicyProbs_tt,N_a,N_z,N_j,pi_z_J,II1,jequalOneDist,simoptions.gpusparse);
        end
    else % simoptions.fastOLG==1
        % PolicyaprimejzPath
        if N_probs==1
            AgentDistnext=AgentDist_FHorz_TPath_SingleStep_IterFast_raw(AgentDist,PolicyForAgentDistIter_tt,N_a,N_z,N_j,pi_z_J_sim,II1,II2,exceptlastj,exceptfirstj,justfirstj,jequalOneDist,simoptions.gpusparse);
        else
            AgentDistnext=AgentDist_FHorz_TPath_SingleStep_IterFast_nProbs_raw(AgentDist,PolicyForAgentDistIter_tt,PolicyProbs_tt,N_a,N_z,N_j,pi_z_J_sim,II1,exceptlastj,exceptfirstj,justfirstj,jequalOneDist,simoptions.gpusparse);
        end
    end
elseif N_z==0 && N_e>0
    if simoptions.fastOLG==0
        % PolicyaprimePath_slowOLG
        if N_probs==1
            AgentDistnext=AgentDist_FHorz_TPath_SingleStep_Iteration_noz_e_raw(AgentDist,PolicyForAgentDistIter_tt,N_a,N_e,N_j,pi_e_J,II1,II2,jequalOneDist,simoptions.gpusparse);
        else
            AgentDistnext=AgentDist_FHorz_TPath_SingleStep_Iteration_nProbs_noz_e_raw(AgentDist,PolicyForAgentDistIter_tt,PolicyProbs_tt,N_a,N_e,N_j,pi_e_J,II1,jequalOneDist,simoptions.gpusparse);
        end
    else % simoptions.fastOLG==1
        % PolicyaprimejPath
        if N_probs==1
            AgentDistnext=AgentDist_FHorz_TPath_SingleStep_IterFast_noz_e_raw(AgentDist,PolicyForAgentDistIter_tt,N_a,N_e,N_j,pi_e_J_sim,II1,II2,exceptlastj,exceptfirstj,justfirstj,jequalOneDist,simoptions.gpusparse);
        else
            AgentDistnext=AgentDist_FHorz_TPath_SingleStep_IterFast_nProbs_noz_e_raw(AgentDist,PolicyForAgentDistIter_tt,PolicyProbs_tt,N_a,N_e,N_j,pi_e_J_sim,II1,exceptlastj,exceptfirstj,justfirstj,jequalOneDist,simoptions.gpusparse);
        end
    end
elseif N_z>0 && N_e>0
    if simoptions.fastOLG==0
        % PolicyaprimezPath_slowOLG
        if N_probs==1
            AgentDistnext=AgentDist_FHorz_TPath_SingleStep_Iteration_e_raw(AgentDist,PolicyForAgentDistIter_tt,N_a,N_z,N_e,N_j,pi_z_J,pi_e_J,II1,II2,jequalOneDist,simoptions.gpusparse);
        else
            AgentDistnext=AgentDist_FHorz_TPath_SingleStep_Iteration_nProbs_e_raw(AgentDist,PolicyForAgentDistIter_tt,PolicyProbs_tt,N_a,N_z,N_e,N_j,pi_z_J,pi_e_J,II1,jequalOneDist,simoptions.gpusparse);
        end
    else % simoptions.fastOLG==1
        % PolicyaprimejzPath
        if N_probs==1
            AgentDistnext=AgentDist_FHorz_TPath_SingleStep_IterFast_e_raw(AgentDist,PolicyForAgentDistIter_tt,N_a,N_z,N_e,N_j,pi_z_J_sim, pi_e_J_sim,II1,II2,exceptlastj,exceptfirstj,justfirstj,jequalOneDist,simoptions.gpusparse);
        else
            AgentDistnext=AgentDist_FHorz_TPath_SingleStep_IterFast_nProbs_e_raw(AgentDist,PolicyForAgentDistIter_tt,PolicyProbs_tt,N_a,N_z,N_e,N_j,pi_z_J_sim,pi_e_J_sim,II1,exceptlastj,exceptfirstj,justfirstj,jequalOneDist,simoptions.gpusparse);
        end
    end
end






end
