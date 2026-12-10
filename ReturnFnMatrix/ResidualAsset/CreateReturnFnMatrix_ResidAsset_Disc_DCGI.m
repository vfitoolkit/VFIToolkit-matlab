function Fmatrix=CreateReturnFnMatrix_ResidAsset_Disc_DCGI(ReturnFn, n_d, n_a1prime, n_a1, n_r, n_z, d_gridvals, a1prime_gridvals, a1_gridvals, r_grid, z_gridvals, ReturnFnParamsCell,Level)
% Residual asset return fn matrix with z (no e, no semiz), for divide-and-conquer and the grid interpolation layer
% a1: standard endogenous state; r: residual asset (it has no aprime, as rprime is determined by rprimeFn)
% d_gridvals, a1prime_gridvals, a1_gridvals and z_gridvals are joint gridvals; if no d variable, just input n_d=0 and d_gridvals=[]
% n_z and z_gridvals can be a subset of the z points (e.g., a single point for lowmemory=1)
%
% Level is about different shapes of inputs/output (as for CreateReturnFnMatrix_ResidAsset_Disc_noz)
% Level=1: a1prime_gridvals and a1_gridvals are grids; output is [N_d,N_a1prime,N_a1,N_r,N_z]
% Level=2: a1prime_gridvals is already an array [N_d,N_a1prime,N_a1,N_r,N_z]; output is [N_d*N_a1prime,N_a1*N_r*N_z]
% Level=3: a1prime_gridvals is already an array [N_d,N_a1prime,1,N_r,N_z]; output is [N_d,N_a1prime,N_a1,N_r,N_z]
% where for Level 2 and 3, n_a1prime is the number of a1prime points per state (not the size of the grid)


N_d=prod(n_d);
N_a1prime=prod(n_a1prime);
N_a1=prod(n_a1);
N_r=prod(n_r);
N_z=prod(n_z);

l_d=length(n_d);
if N_d==0
    l_d=0;
    N_d=1; % for the reshapes, there is a singular first dimension
end
l_a1=length(n_a1);
l_r=length(n_r);
l_z=size(z_gridvals,2);
if l_d>4
    error('Using GPU for the return fn does not allow for more than four of d variable (you have length(n_d)>4)')
end
if l_a1>4
    error('Using GPU for the return fn does not allow for more than four of a variable (you have length(n_a)>4)')
end
if l_r>1
    error('residual asset only supports one residual asset (you have length(n_r)>1)')
end
if l_z>5
    error('Using GPU for the return fn does not allow for more than five of z variable (you have length(n_z)>5)')
end


if Level==1
    if l_a1>=1
        a1prime1vals=shiftdim(a1prime_gridvals(:,1),-1);
        if l_a1>=2
            a1prime2vals=shiftdim(a1prime_gridvals(:,2),-1);
            if l_a1>=3
                a1prime3vals=shiftdim(a1prime_gridvals(:,3),-1);
                if l_a1>=4
                    a1prime4vals=shiftdim(a1prime_gridvals(:,4),-1);
                end
            end
        end
    end
elseif Level==2 || Level==3
    if l_a1>=1
        a1prime1vals=a1prime_gridvals;
        if l_a1>=2
            error('Cannot yet do divide-and-conquer or grid interpolation layer with residualasset when there is more than one standard asset')
        end
    end
end
if l_a1>=1
    a1vals=shiftdim(a1_gridvals(:,1),-2);
    if l_a1>=2
        a2vals=shiftdim(a1_gridvals(:,2),-2);
        if l_a1>=3
            a3vals=shiftdim(a1_gridvals(:,3),-2);
            if l_a1>=4
                a4vals=shiftdim(a1_gridvals(:,4),-2);
            end
        end
    end
end
rvals=shiftdim(r_grid,-3);
z1vals=shiftdim(z_gridvals(:,1),-4);
if l_z>=2
    z2vals=shiftdim(z_gridvals(:,2),-4);
    if l_z>=3
        z3vals=shiftdim(z_gridvals(:,3),-4);
        if l_z>=4
            z4vals=shiftdim(z_gridvals(:,4),-4);
            if l_z>=5
                z5vals=shiftdim(z_gridvals(:,5),-4);
            end
        end
    end
end


if l_d==0
    if l_a1==1
        if l_z==1
            Fmatrix=arrayfun(ReturnFn, a1prime1vals, a1vals, rvals, z1vals, ReturnFnParamsCell{:});
        elseif l_z==2
            Fmatrix=arrayfun(ReturnFn, a1prime1vals, a1vals, rvals, z1vals,z2vals, ReturnFnParamsCell{:});
        elseif l_z==3
            Fmatrix=arrayfun(ReturnFn, a1prime1vals, a1vals, rvals, z1vals,z2vals,z3vals, ReturnFnParamsCell{:});
        elseif l_z==4
            Fmatrix=arrayfun(ReturnFn, a1prime1vals, a1vals, rvals, z1vals,z2vals,z3vals,z4vals, ReturnFnParamsCell{:});
        elseif l_z==5
            Fmatrix=arrayfun(ReturnFn, a1prime1vals, a1vals, rvals, z1vals,z2vals,z3vals,z4vals,z5vals, ReturnFnParamsCell{:});
        end
    elseif l_a1==2
        if l_z==1
            Fmatrix=arrayfun(ReturnFn, a1prime1vals,a1prime2vals, a1vals,a2vals, rvals, z1vals, ReturnFnParamsCell{:});
        elseif l_z==2
            Fmatrix=arrayfun(ReturnFn, a1prime1vals,a1prime2vals, a1vals,a2vals, rvals, z1vals,z2vals, ReturnFnParamsCell{:});
        elseif l_z==3
            Fmatrix=arrayfun(ReturnFn, a1prime1vals,a1prime2vals, a1vals,a2vals, rvals, z1vals,z2vals,z3vals, ReturnFnParamsCell{:});
        elseif l_z==4
            Fmatrix=arrayfun(ReturnFn, a1prime1vals,a1prime2vals, a1vals,a2vals, rvals, z1vals,z2vals,z3vals,z4vals, ReturnFnParamsCell{:});
        elseif l_z==5
            Fmatrix=arrayfun(ReturnFn, a1prime1vals,a1prime2vals, a1vals,a2vals, rvals, z1vals,z2vals,z3vals,z4vals,z5vals, ReturnFnParamsCell{:});
        end
    elseif l_a1==3
        if l_z==1
            Fmatrix=arrayfun(ReturnFn, a1prime1vals,a1prime2vals,a1prime3vals, a1vals,a2vals,a3vals, rvals, z1vals, ReturnFnParamsCell{:});
        elseif l_z==2
            Fmatrix=arrayfun(ReturnFn, a1prime1vals,a1prime2vals,a1prime3vals, a1vals,a2vals,a3vals, rvals, z1vals,z2vals, ReturnFnParamsCell{:});
        elseif l_z==3
            Fmatrix=arrayfun(ReturnFn, a1prime1vals,a1prime2vals,a1prime3vals, a1vals,a2vals,a3vals, rvals, z1vals,z2vals,z3vals, ReturnFnParamsCell{:});
        elseif l_z==4
            Fmatrix=arrayfun(ReturnFn, a1prime1vals,a1prime2vals,a1prime3vals, a1vals,a2vals,a3vals, rvals, z1vals,z2vals,z3vals,z4vals, ReturnFnParamsCell{:});
        elseif l_z==5
            Fmatrix=arrayfun(ReturnFn, a1prime1vals,a1prime2vals,a1prime3vals, a1vals,a2vals,a3vals, rvals, z1vals,z2vals,z3vals,z4vals,z5vals, ReturnFnParamsCell{:});
        end
    elseif l_a1==4
        if l_z==1
            Fmatrix=arrayfun(ReturnFn, a1prime1vals,a1prime2vals,a1prime3vals,a1prime4vals, a1vals,a2vals,a3vals,a4vals, rvals, z1vals, ReturnFnParamsCell{:});
        elseif l_z==2
            Fmatrix=arrayfun(ReturnFn, a1prime1vals,a1prime2vals,a1prime3vals,a1prime4vals, a1vals,a2vals,a3vals,a4vals, rvals, z1vals,z2vals, ReturnFnParamsCell{:});
        elseif l_z==3
            Fmatrix=arrayfun(ReturnFn, a1prime1vals,a1prime2vals,a1prime3vals,a1prime4vals, a1vals,a2vals,a3vals,a4vals, rvals, z1vals,z2vals,z3vals, ReturnFnParamsCell{:});
        elseif l_z==4
            Fmatrix=arrayfun(ReturnFn, a1prime1vals,a1prime2vals,a1prime3vals,a1prime4vals, a1vals,a2vals,a3vals,a4vals, rvals, z1vals,z2vals,z3vals,z4vals, ReturnFnParamsCell{:});
        elseif l_z==5
            Fmatrix=arrayfun(ReturnFn, a1prime1vals,a1prime2vals,a1prime3vals,a1prime4vals, a1vals,a2vals,a3vals,a4vals, rvals, z1vals,z2vals,z3vals,z4vals,z5vals, ReturnFnParamsCell{:});
        end
    end
elseif l_d==1
    if l_a1==1
        if l_z==1
            Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1), a1prime1vals, a1vals, rvals, z1vals, ReturnFnParamsCell{:});
        elseif l_z==2
            Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1), a1prime1vals, a1vals, rvals, z1vals,z2vals, ReturnFnParamsCell{:});
        elseif l_z==3
            Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1), a1prime1vals, a1vals, rvals, z1vals,z2vals,z3vals, ReturnFnParamsCell{:});
        elseif l_z==4
            Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1), a1prime1vals, a1vals, rvals, z1vals,z2vals,z3vals,z4vals, ReturnFnParamsCell{:});
        elseif l_z==5
            Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1), a1prime1vals, a1vals, rvals, z1vals,z2vals,z3vals,z4vals,z5vals, ReturnFnParamsCell{:});
        end
    elseif l_a1==2
        if l_z==1
            Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1), a1prime1vals,a1prime2vals, a1vals,a2vals, rvals, z1vals, ReturnFnParamsCell{:});
        elseif l_z==2
            Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1), a1prime1vals,a1prime2vals, a1vals,a2vals, rvals, z1vals,z2vals, ReturnFnParamsCell{:});
        elseif l_z==3
            Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1), a1prime1vals,a1prime2vals, a1vals,a2vals, rvals, z1vals,z2vals,z3vals, ReturnFnParamsCell{:});
        elseif l_z==4
            Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1), a1prime1vals,a1prime2vals, a1vals,a2vals, rvals, z1vals,z2vals,z3vals,z4vals, ReturnFnParamsCell{:});
        elseif l_z==5
            Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1), a1prime1vals,a1prime2vals, a1vals,a2vals, rvals, z1vals,z2vals,z3vals,z4vals,z5vals, ReturnFnParamsCell{:});
        end
    elseif l_a1==3
        if l_z==1
            Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1), a1prime1vals,a1prime2vals,a1prime3vals, a1vals,a2vals,a3vals, rvals, z1vals, ReturnFnParamsCell{:});
        elseif l_z==2
            Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1), a1prime1vals,a1prime2vals,a1prime3vals, a1vals,a2vals,a3vals, rvals, z1vals,z2vals, ReturnFnParamsCell{:});
        elseif l_z==3
            Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1), a1prime1vals,a1prime2vals,a1prime3vals, a1vals,a2vals,a3vals, rvals, z1vals,z2vals,z3vals, ReturnFnParamsCell{:});
        elseif l_z==4
            Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1), a1prime1vals,a1prime2vals,a1prime3vals, a1vals,a2vals,a3vals, rvals, z1vals,z2vals,z3vals,z4vals, ReturnFnParamsCell{:});
        elseif l_z==5
            Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1), a1prime1vals,a1prime2vals,a1prime3vals, a1vals,a2vals,a3vals, rvals, z1vals,z2vals,z3vals,z4vals,z5vals, ReturnFnParamsCell{:});
        end
    elseif l_a1==4
        if l_z==1
            Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1), a1prime1vals,a1prime2vals,a1prime3vals,a1prime4vals, a1vals,a2vals,a3vals,a4vals, rvals, z1vals, ReturnFnParamsCell{:});
        elseif l_z==2
            Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1), a1prime1vals,a1prime2vals,a1prime3vals,a1prime4vals, a1vals,a2vals,a3vals,a4vals, rvals, z1vals,z2vals, ReturnFnParamsCell{:});
        elseif l_z==3
            Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1), a1prime1vals,a1prime2vals,a1prime3vals,a1prime4vals, a1vals,a2vals,a3vals,a4vals, rvals, z1vals,z2vals,z3vals, ReturnFnParamsCell{:});
        elseif l_z==4
            Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1), a1prime1vals,a1prime2vals,a1prime3vals,a1prime4vals, a1vals,a2vals,a3vals,a4vals, rvals, z1vals,z2vals,z3vals,z4vals, ReturnFnParamsCell{:});
        elseif l_z==5
            Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1), a1prime1vals,a1prime2vals,a1prime3vals,a1prime4vals, a1vals,a2vals,a3vals,a4vals, rvals, z1vals,z2vals,z3vals,z4vals,z5vals, ReturnFnParamsCell{:});
        end
    end
elseif l_d==2
    if l_a1==1
        if l_z==1
            Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2), a1prime1vals, a1vals, rvals, z1vals, ReturnFnParamsCell{:});
        elseif l_z==2
            Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2), a1prime1vals, a1vals, rvals, z1vals,z2vals, ReturnFnParamsCell{:});
        elseif l_z==3
            Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2), a1prime1vals, a1vals, rvals, z1vals,z2vals,z3vals, ReturnFnParamsCell{:});
        elseif l_z==4
            Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2), a1prime1vals, a1vals, rvals, z1vals,z2vals,z3vals,z4vals, ReturnFnParamsCell{:});
        elseif l_z==5
            Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2), a1prime1vals, a1vals, rvals, z1vals,z2vals,z3vals,z4vals,z5vals, ReturnFnParamsCell{:});
        end
    elseif l_a1==2
        if l_z==1
            Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2), a1prime1vals,a1prime2vals, a1vals,a2vals, rvals, z1vals, ReturnFnParamsCell{:});
        elseif l_z==2
            Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2), a1prime1vals,a1prime2vals, a1vals,a2vals, rvals, z1vals,z2vals, ReturnFnParamsCell{:});
        elseif l_z==3
            Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2), a1prime1vals,a1prime2vals, a1vals,a2vals, rvals, z1vals,z2vals,z3vals, ReturnFnParamsCell{:});
        elseif l_z==4
            Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2), a1prime1vals,a1prime2vals, a1vals,a2vals, rvals, z1vals,z2vals,z3vals,z4vals, ReturnFnParamsCell{:});
        elseif l_z==5
            Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2), a1prime1vals,a1prime2vals, a1vals,a2vals, rvals, z1vals,z2vals,z3vals,z4vals,z5vals, ReturnFnParamsCell{:});
        end
    elseif l_a1==3
        if l_z==1
            Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2), a1prime1vals,a1prime2vals,a1prime3vals, a1vals,a2vals,a3vals, rvals, z1vals, ReturnFnParamsCell{:});
        elseif l_z==2
            Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2), a1prime1vals,a1prime2vals,a1prime3vals, a1vals,a2vals,a3vals, rvals, z1vals,z2vals, ReturnFnParamsCell{:});
        elseif l_z==3
            Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2), a1prime1vals,a1prime2vals,a1prime3vals, a1vals,a2vals,a3vals, rvals, z1vals,z2vals,z3vals, ReturnFnParamsCell{:});
        elseif l_z==4
            Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2), a1prime1vals,a1prime2vals,a1prime3vals, a1vals,a2vals,a3vals, rvals, z1vals,z2vals,z3vals,z4vals, ReturnFnParamsCell{:});
        elseif l_z==5
            Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2), a1prime1vals,a1prime2vals,a1prime3vals, a1vals,a2vals,a3vals, rvals, z1vals,z2vals,z3vals,z4vals,z5vals, ReturnFnParamsCell{:});
        end
    elseif l_a1==4
        if l_z==1
            Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2), a1prime1vals,a1prime2vals,a1prime3vals,a1prime4vals, a1vals,a2vals,a3vals,a4vals, rvals, z1vals, ReturnFnParamsCell{:});
        elseif l_z==2
            Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2), a1prime1vals,a1prime2vals,a1prime3vals,a1prime4vals, a1vals,a2vals,a3vals,a4vals, rvals, z1vals,z2vals, ReturnFnParamsCell{:});
        elseif l_z==3
            Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2), a1prime1vals,a1prime2vals,a1prime3vals,a1prime4vals, a1vals,a2vals,a3vals,a4vals, rvals, z1vals,z2vals,z3vals, ReturnFnParamsCell{:});
        elseif l_z==4
            Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2), a1prime1vals,a1prime2vals,a1prime3vals,a1prime4vals, a1vals,a2vals,a3vals,a4vals, rvals, z1vals,z2vals,z3vals,z4vals, ReturnFnParamsCell{:});
        elseif l_z==5
            Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2), a1prime1vals,a1prime2vals,a1prime3vals,a1prime4vals, a1vals,a2vals,a3vals,a4vals, rvals, z1vals,z2vals,z3vals,z4vals,z5vals, ReturnFnParamsCell{:});
        end
    end
elseif l_d==3
    if l_a1==1
        if l_z==1
            Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3), a1prime1vals, a1vals, rvals, z1vals, ReturnFnParamsCell{:});
        elseif l_z==2
            Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3), a1prime1vals, a1vals, rvals, z1vals,z2vals, ReturnFnParamsCell{:});
        elseif l_z==3
            Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3), a1prime1vals, a1vals, rvals, z1vals,z2vals,z3vals, ReturnFnParamsCell{:});
        elseif l_z==4
            Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3), a1prime1vals, a1vals, rvals, z1vals,z2vals,z3vals,z4vals, ReturnFnParamsCell{:});
        elseif l_z==5
            Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3), a1prime1vals, a1vals, rvals, z1vals,z2vals,z3vals,z4vals,z5vals, ReturnFnParamsCell{:});
        end
    elseif l_a1==2
        if l_z==1
            Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3), a1prime1vals,a1prime2vals, a1vals,a2vals, rvals, z1vals, ReturnFnParamsCell{:});
        elseif l_z==2
            Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3), a1prime1vals,a1prime2vals, a1vals,a2vals, rvals, z1vals,z2vals, ReturnFnParamsCell{:});
        elseif l_z==3
            Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3), a1prime1vals,a1prime2vals, a1vals,a2vals, rvals, z1vals,z2vals,z3vals, ReturnFnParamsCell{:});
        elseif l_z==4
            Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3), a1prime1vals,a1prime2vals, a1vals,a2vals, rvals, z1vals,z2vals,z3vals,z4vals, ReturnFnParamsCell{:});
        elseif l_z==5
            Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3), a1prime1vals,a1prime2vals, a1vals,a2vals, rvals, z1vals,z2vals,z3vals,z4vals,z5vals, ReturnFnParamsCell{:});
        end
    elseif l_a1==3
        if l_z==1
            Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3), a1prime1vals,a1prime2vals,a1prime3vals, a1vals,a2vals,a3vals, rvals, z1vals, ReturnFnParamsCell{:});
        elseif l_z==2
            Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3), a1prime1vals,a1prime2vals,a1prime3vals, a1vals,a2vals,a3vals, rvals, z1vals,z2vals, ReturnFnParamsCell{:});
        elseif l_z==3
            Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3), a1prime1vals,a1prime2vals,a1prime3vals, a1vals,a2vals,a3vals, rvals, z1vals,z2vals,z3vals, ReturnFnParamsCell{:});
        elseif l_z==4
            Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3), a1prime1vals,a1prime2vals,a1prime3vals, a1vals,a2vals,a3vals, rvals, z1vals,z2vals,z3vals,z4vals, ReturnFnParamsCell{:});
        elseif l_z==5
            Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3), a1prime1vals,a1prime2vals,a1prime3vals, a1vals,a2vals,a3vals, rvals, z1vals,z2vals,z3vals,z4vals,z5vals, ReturnFnParamsCell{:});
        end
    elseif l_a1==4
        if l_z==1
            Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3), a1prime1vals,a1prime2vals,a1prime3vals,a1prime4vals, a1vals,a2vals,a3vals,a4vals, rvals, z1vals, ReturnFnParamsCell{:});
        elseif l_z==2
            Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3), a1prime1vals,a1prime2vals,a1prime3vals,a1prime4vals, a1vals,a2vals,a3vals,a4vals, rvals, z1vals,z2vals, ReturnFnParamsCell{:});
        elseif l_z==3
            Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3), a1prime1vals,a1prime2vals,a1prime3vals,a1prime4vals, a1vals,a2vals,a3vals,a4vals, rvals, z1vals,z2vals,z3vals, ReturnFnParamsCell{:});
        elseif l_z==4
            Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3), a1prime1vals,a1prime2vals,a1prime3vals,a1prime4vals, a1vals,a2vals,a3vals,a4vals, rvals, z1vals,z2vals,z3vals,z4vals, ReturnFnParamsCell{:});
        elseif l_z==5
            Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3), a1prime1vals,a1prime2vals,a1prime3vals,a1prime4vals, a1vals,a2vals,a3vals,a4vals, rvals, z1vals,z2vals,z3vals,z4vals,z5vals, ReturnFnParamsCell{:});
        end
    end
elseif l_d==4
    if l_a1==1
        if l_z==1
            Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3),d_gridvals(:,4), a1prime1vals, a1vals, rvals, z1vals, ReturnFnParamsCell{:});
        elseif l_z==2
            Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3),d_gridvals(:,4), a1prime1vals, a1vals, rvals, z1vals,z2vals, ReturnFnParamsCell{:});
        elseif l_z==3
            Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3),d_gridvals(:,4), a1prime1vals, a1vals, rvals, z1vals,z2vals,z3vals, ReturnFnParamsCell{:});
        elseif l_z==4
            Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3),d_gridvals(:,4), a1prime1vals, a1vals, rvals, z1vals,z2vals,z3vals,z4vals, ReturnFnParamsCell{:});
        elseif l_z==5
            Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3),d_gridvals(:,4), a1prime1vals, a1vals, rvals, z1vals,z2vals,z3vals,z4vals,z5vals, ReturnFnParamsCell{:});
        end
    elseif l_a1==2
        if l_z==1
            Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3),d_gridvals(:,4), a1prime1vals,a1prime2vals, a1vals,a2vals, rvals, z1vals, ReturnFnParamsCell{:});
        elseif l_z==2
            Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3),d_gridvals(:,4), a1prime1vals,a1prime2vals, a1vals,a2vals, rvals, z1vals,z2vals, ReturnFnParamsCell{:});
        elseif l_z==3
            Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3),d_gridvals(:,4), a1prime1vals,a1prime2vals, a1vals,a2vals, rvals, z1vals,z2vals,z3vals, ReturnFnParamsCell{:});
        elseif l_z==4
            Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3),d_gridvals(:,4), a1prime1vals,a1prime2vals, a1vals,a2vals, rvals, z1vals,z2vals,z3vals,z4vals, ReturnFnParamsCell{:});
        elseif l_z==5
            Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3),d_gridvals(:,4), a1prime1vals,a1prime2vals, a1vals,a2vals, rvals, z1vals,z2vals,z3vals,z4vals,z5vals, ReturnFnParamsCell{:});
        end
    elseif l_a1==3
        if l_z==1
            Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3),d_gridvals(:,4), a1prime1vals,a1prime2vals,a1prime3vals, a1vals,a2vals,a3vals, rvals, z1vals, ReturnFnParamsCell{:});
        elseif l_z==2
            Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3),d_gridvals(:,4), a1prime1vals,a1prime2vals,a1prime3vals, a1vals,a2vals,a3vals, rvals, z1vals,z2vals, ReturnFnParamsCell{:});
        elseif l_z==3
            Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3),d_gridvals(:,4), a1prime1vals,a1prime2vals,a1prime3vals, a1vals,a2vals,a3vals, rvals, z1vals,z2vals,z3vals, ReturnFnParamsCell{:});
        elseif l_z==4
            Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3),d_gridvals(:,4), a1prime1vals,a1prime2vals,a1prime3vals, a1vals,a2vals,a3vals, rvals, z1vals,z2vals,z3vals,z4vals, ReturnFnParamsCell{:});
        elseif l_z==5
            Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3),d_gridvals(:,4), a1prime1vals,a1prime2vals,a1prime3vals, a1vals,a2vals,a3vals, rvals, z1vals,z2vals,z3vals,z4vals,z5vals, ReturnFnParamsCell{:});
        end
    elseif l_a1==4
        if l_z==1
            Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3),d_gridvals(:,4), a1prime1vals,a1prime2vals,a1prime3vals,a1prime4vals, a1vals,a2vals,a3vals,a4vals, rvals, z1vals, ReturnFnParamsCell{:});
        elseif l_z==2
            Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3),d_gridvals(:,4), a1prime1vals,a1prime2vals,a1prime3vals,a1prime4vals, a1vals,a2vals,a3vals,a4vals, rvals, z1vals,z2vals, ReturnFnParamsCell{:});
        elseif l_z==3
            Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3),d_gridvals(:,4), a1prime1vals,a1prime2vals,a1prime3vals,a1prime4vals, a1vals,a2vals,a3vals,a4vals, rvals, z1vals,z2vals,z3vals, ReturnFnParamsCell{:});
        elseif l_z==4
            Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3),d_gridvals(:,4), a1prime1vals,a1prime2vals,a1prime3vals,a1prime4vals, a1vals,a2vals,a3vals,a4vals, rvals, z1vals,z2vals,z3vals,z4vals, ReturnFnParamsCell{:});
        elseif l_z==5
            Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3),d_gridvals(:,4), a1prime1vals,a1prime2vals,a1prime3vals,a1prime4vals, a1vals,a2vals,a3vals,a4vals, rvals, z1vals,z2vals,z3vals,z4vals,z5vals, ReturnFnParamsCell{:});
        end
    end
end

if Level==1 || Level==3
    Fmatrix=reshape(Fmatrix,[N_d,N_a1prime,N_a1,N_r,N_z]);
elseif Level==2
    Fmatrix=reshape(Fmatrix,[N_d*N_a1prime,N_a1*N_r*N_z]);
end

end
