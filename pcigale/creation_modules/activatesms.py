# -*- coding: utf-8 -*-
# Copyright (C) 2015-2016
# Licensed under the CeCILL-v2 licence - see Licence_CeCILL_V2-en.txt
# Author: Johannes Buchner

"""
Supermassive star spectrum
==================================================

"""
from collections import OrderedDict
import numpy as np
from pcigale.data import Database
from . import CreationModule

class ActivateSMS(CreationModule):
    """Template for SMS"""

    parameter_list = OrderedDict([
        ('template', (
            'str',
            "template name"
            "Possible values are: SMS_T7L9_Z1m2 SMS_T7L9_Zsun",
            'SMS_T7L9_Zsun'
        )),
    ])

    def _init_code(self):
        """Get the template set out of the database"""
        name = self.parameters["template"]

        with Database() as base:
            self.template = base.get_ActivateMorNetzer2012Torus(name)
            

    def process(self, sed):
        """Add the AGN contributions

        Parameters
        ----------
        sed: pcigale.sed.SED object
        parameters: dictionary containing the parameters

        """
        l_agn = sed.info["agn.lum5100A"] / 510
        sed.add_module(self.name, self.parameters)
        sed.add_contribution('agn.activate_SMS', self.template.wave, l_agn * self.template.lumin)

# CreationModule to be returned by get_module
Module = ActivateSMS
